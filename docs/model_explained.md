# How our model works: SAM 3 + NIR, layer by layer
Group 7 · Few-Shot Habitat Mapping for Biodiversity Monitoring · technical explainer · 23 November 2026 · every size and shape below was measured on the real facebook/sam3 weights (transformers 5.18.0) or read from our code (train/sam3_rgbi.py, train/data.py, scripts/train_sam3.py)

## At a glance

- **What the model does:** it takes one 512 × 512 aerial patch (R, G, B and optionally NIR) and returns, for every pixel, one of 12 land-cover classes.
- **What it is:** SAM 3 (840.4 M parameters) with four changes. (1) The first layer is widened so that it can read NIR. (2) Small LoRA matrices are trained inside the frozen image encoder. (3) Optionally, an NDVI adapter is added to every ViT block. (4) SAM 3's built-in semantic head is used and trained, asked once per class with a fixed text phrase.
- **What is trained:** 16.30 M parameters for `rgb`, 16.51 M for `rgbi`, 18.67 M for `rgb_ndvi` and 18.87 M for `rgbi_ndvi`. That is about 2 % of SAM 3. Everything else stays exactly as pretrained.
- **Every addition starts as an exact no-op.** At step 0, the NIR filters, the LoRA matrices and the adapter's output layer are zero. So all four arms start from the same function as pretrained SAM 3. We checked this on the real weights: the output difference is 0.0.
- **How the weights move:** BCE + Dice loss on each (image, class prompt) pair, backpropagation through the frozen network into the trained parts, and AdamW with warm-up and cosine decay. Section 9 walks through one optimizer step.

Where each of your questions is answered:

| Question | Section |
|---|---|
| How does the model work, in depth? | 2 and 3 (forward pass with shapes) |
| The layers, the adapters, everything else | 2, 3, 5, 6 |
| How NIR was integrated: the Conv2d layer | 4 |
| Why 16 M parameters, why those and not others | 8 |
| LoRA: was it added later? | 6.5 (no) |
| The semantic segmenter of SAM 3 | 7 |
| How training updates the weights, in depth | 9 |

## 1. The task and the idea in one page

**Task.** FLAIR-HUB patches are 512 × 512 pixels at 20 cm, with four bands (R, G, B, NIR). Every pixel has a label, and we evaluate 12 classes: building, pervious surface, impervious surface, bare soil, water, coniferous, deciduous, brushwood, vineyard, herbaceous vegetation, agricultural land and plowed land. The output must be a dense class map.

**Why SAM 3 at all.** SAM 3 was trained by Meta on a very large amount of images to segment "concepts" named by a short text phrase ("conifer tree"). Its image encoder already knows edges, textures and objects. We reuse that knowledge and teach it only what is new: our 12 classes, the aerial viewpoint and, in the NIR arms, the fourth band.

**The problem SAM 3 has with our data.**

1. It reads exactly 3 channels.
2. It returns instance masks ("every tree"), while our classes are areas ("stuff").
3. Its full size (840 M parameters) cannot be fine-tuned on a shared 16 GB GPU.

Our model answers these with:

1. a widened first layer (section 4);
2. the built-in semantic head (section 7);
3. LoRA plus a small set of trained parts (sections 6 and 8).

**The experiment.** The four arms differ only in how NIR enters the model:

| Arm | NIR as a 4th input channel? | NDVI adapter? | Trainable parameters |
|---|---|---|---|
| `rgb` | no | no | 16,304,641 |
| `rgbi` | yes | no | 16,505,345 |
| `rgb_ndvi` (VegSAM-style) | no (ViT sees RGB only) | yes | 18,672,129 |
| `rgbi_ndvi` | yes | yes | 18,872,833 |

The first three counts were measured on the built models. The fourth is the `rgbi` count plus the adapter (2,367,488).

## 2. SAM 3 as it comes: the parts and their sizes

SAM 3 consists of eight top-level parts. The table lists all of them, measured on the downloaded weights, and what our model does with each.

| Part | Parameters | What it does in SAM 3 | In our model |
|---|---|---|---|
| Vision encoder: ViT backbone | 446.2 M | turns the image into 72 × 72 feature tokens | frozen, LoRA added, first layer widened |
| Vision encoder: FPN neck | 7.8 M | makes 4 feature maps of different resolutions | frozen, used |
| Text encoder (CLIP-style) | 353.5 M | turns a phrase into token features | run once for 12 phrases, then deleted |
| Text projection | 0.26 M | maps text features to width 256 | used once (part of the cached features) |
| DETR encoder | 9.47 M | fuses image tokens with the text prompt | **trained**, used |
| Mask decoder | 2.30 M | instance masks and the semantic map | semantic path **trained** (2.04 M), instance parts frozen |
| DETR decoder | 11.6 M | object queries to find instances | not used |
| Geometry encoder | 8.1 M | box and point prompts | not used |
| Dot-product scoring | 1.2 M | scores each instance against the prompt | not used |
| **Total** | **840.4 M** | | |

A fresh count gives 840,376,374 parameters, and no weight is shared between two modules. Our earlier documents say 840.6 M. The 0.03 % difference changes nothing here, but use 840.4 M from now on.

SAM 3 is built for **instance** segmentation, which goes text prompt to DETR encoder to DETR decoder (object queries) to instance masks and scores. Next to that path it has a **semantic** output, which skips the DETR decoder entirely. We use only that semantic path. So the DETR decoder, geometry encoder and scoring module never run in our forward pass. They stay loaded in memory but do nothing.

## 3. Walking one image through the model

![Figure 1. The whole model. Green: trained by us. Orange: added by us. Grey: pretrained and frozen. Dashed: loaded but never run. Shapes are for one image; B = images in the batch.](docs/fig/model_overview.png){full}

The shapes below are for one image and one class prompt. In training, each image is paired with 3 prompts. The image part (3.1 to 3.5) runs **once per image**, and the prompt part (3.6 to 3.8) runs **once per prompt**. That is why the code has separate `encode` and `decode` functions.

### 3.1 Input

`train/data.py` reads the GeoTIFF as 4 bands of uint8 (0 to 255) in the order R, G, B, NIR (band order verified on the files). The `rgb` arm drops band 4. During training the patch is rotated by 0 to 3 quarter turns and flipped with probability 0.5. Aerial images have no "up", so this is free extra data.

Every band, including NIR, is normalised the way SAM 3 expects, (x / 255 − 0.5) / 0.5, so values lie in [−1, 1]. The patch is then resized bilinearly from 512 × 512 to **1008 × 1008**, SAM 3's native size. 1008 = 72 × 14, which matters for the next step.

### 3.2 Patch embedding: from pixels to tokens

The image is cut into non-overlapping 14 × 14 pixel squares: 1008 / 14 = 72 squares per side, so 72 × 72 = **5,184 patches**. A single convolution, Conv2d(3 to 1024, kernel 14, stride 14, no bias), turns every patch into a vector of 1024 numbers, a **token**. Each of the 1024 output numbers is one learned filter of size 3 × 14 × 14 multiplied with the patch and summed. This is the only layer in SAM 3 that touches the colour channels, and it is where NIR enters (section 4).

Output: 72 × 72 tokens × 1024 = (B, 72, 72, 1024).

### 3.3 Position embedding

A transformer has no built-in sense of "where", so a learned vector is added to every token to mark its position. SAM 3 learned a 24 × 24 grid of these vectors (589,824 numbers). For our 72 × 72 grid it **tiles** that grid 3 × 3 (copies it, no interpolation). This part is frozen. Inside the attention layers, SAM 3 also uses rotary position encoding (RoPE, axial, no parameters) for relative positions.

### 3.4 The ViT backbone: 32 blocks

The tokens pass through a LayerNorm and then **32 identical transformer blocks** (Figure 2). Width 1024, 16 attention heads of 64 dimensions each. One block:

1. `LayerNorm 1`, then **self-attention**. Every token makes a query q, a key k and a value v (each a 1024 × 1024 linear layer: `q_proj`, `k_proj`, `v_proj`). It compares its query with the keys of other tokens: weights = softmax(q · k / 8), where q · k is the dot product of a query and a key, and 8 = √64, the head size. It then takes the weighted average of their values. `o_proj` (1024 × 1024) mixes the 16 heads back together.
2. **Where the attention looks.** In 28 of the 32 blocks, attention stays inside non-overlapping **24 × 24 windows**. The 72 × 72 grid has 9 windows of 576 tokens each. That is cheap and local. Blocks **7, 15, 23 and 31** (counting from 0) use **global** attention, where every one of the 5,184 tokens can look at every other. These four blocks pass information across the whole image.
3. Add the block's input back (residual connection), then `LayerNorm 2` and an **MLP** (1024 to 4736 to 1024, GELU), and add the residual again.

One block holds 13.9 M weights, and the 32 blocks hold 445.0 M. All of them are frozen. What we train inside the blocks is LoRA (section 6) and, in the `_ndvi` arms, the adapter's addition after each block (section 5).

![Figure 2. One ViT block with our additions: LoRA on the four attention projections (green) and the NDVI adapter output added after the block (orange).](docs/fig/model_vit_block.png)

### 3.5 FPN neck: four resolutions

The final 72 × 72 × 1024 tokens are reshaped into an image-like grid. The neck (7.8 M, frozen) makes four feature maps of 256 channels:

| Level | Size | How |
|---|---|---|
| 0 | 288 × 288 | two transposed convolutions (upsample × 4) |
| 1 | 144 × 144 | one transposed convolution (× 2) |
| 2 | 72 × 72 | 1 × 1 conv (same size) |
| 3 | 36 × 36 | max-pool (× 0.5) |

Each level then gets a 1 × 1 and a 3 × 3 convolution. The semantic path uses levels 0 to 2. Level 3 is computed but **dropped** (`fpn_hidden_states[:-1]` in `encode`). This matches what SAM 3 itself does for its semantic output; we checked our forward against `Sam3Model(...).semantic_seg`.

### 3.6 The text prompt

Each class has one fixed phrase, written before any result was seen (`models/sam3_fss.CLASS_PHRASES`): building, lawn, paved road, bare soil, water, conifer tree, deciduous tree, shrub, vineyard, grass, crop field, plowed field. When the model is built, SAM 3's text encoder runs **once** on these 12 phrases. Each phrase becomes 32 token vectors of width 256 (padded; the real phrases are 3 to 6 tokens long, and a mask hides the padding). The result (12 × 32 × 256) is stored as a constant, and the 353.5 M-parameter text encoder is deleted from memory. Since the phrases never change, its output never changes either, so there is nothing to gain from keeping or training it.

### 3.7 DETR encoder: where image meets text (trained, 9.47 M)

Input: the 72 × 72 map (level 2) flattened to 5,184 image tokens of width 256, plus a fixed sine position encoding, plus the 32 text tokens of the prompted class. Six layers, each with:

1. **self-attention over all 5,184 image tokens** (global, 8 heads), so every location can see the whole patch;
2. **cross-attention from the image tokens to the text tokens**, so every location asks "how does the prompt relate to me?";
3. an MLP (256 to 2048 to 256, ReLU), with LayerNorm and residual connections around each step. Dropout is 0.1 during training.

After six layers, each image token "knows" which class is being asked about. With 3 prompts per image, the image features are copied 3 times, and each copy is fused with a different phrase.

### 3.8 Mask decoder, semantic path (trained, 2.04 M)

1. **Prompt cross-attention** (263 k): the image tokens attend to the text once more.
2. **Pixel decoder** (an FPN in reverse). It starts from the 72 × 72 output of the DETR encoder, upsamples it to 144 × 144, adds the neck's 144 map (skip connection) and applies a 3 × 3 conv, GroupNorm and ReLU. It then upsamples to 288 × 288, adds the neck's 288 map and applies another 3 × 3 conv, GroupNorm and ReLU. The skip connections bring back the fine detail that the 72 × 72 tokens lost.
3. **Semantic projection:** a 1 × 1 convolution, 256 to 1. That is **257 numbers** (256 weights and 1 bias), which turn each pixel's 256 features into one logit.

Output: **one logit map of 288 × 288 per prompt**. A high logit means "this pixel belongs to the prompted class".

The pixel decoder has three conv stages, but with three input maps the loop runs only twice. **Stage 3 (590,592 parameters) never runs.** We confirmed this with hooks on the real model. Its parameters are marked trainable but never get a gradient, so they never change (see 8.4).

### 3.9 From logits to a class map

- **Training:** the 288 × 288 logits are upsampled bilinearly to 512 × 512 and compared with the binary mask of the prompted class (section 9).
- **Test:** the image is encoded once, then all 12 prompts are decoded, 4 at a time to limit memory. The 12 maps are upsampled to 512 × 512, and every pixel takes the class with the **highest logit** (argmax). There is no threshold and no "background": every pixel gets one of the 12 classes. Pixels labelled 13 to 19 (rare classes) are ignored in the scores.

## 4. How NIR gets in: the widened Conv2d

SAM 3 has exactly one layer that reads the colour channels. To give the model NIR as a channel, we change only that layer.

![Figure 3. The patch embedding for one 14 × 14 patch. Each of the 1024 filters now has 4 slices; the NIR slice starts at zero.](docs/fig/model_patch_embed.png)

### 4.1 The operation

The pretrained layer has weights W of shape (1024, 3, 14, 14): 602,112 numbers. For filter k and one patch P, the token value is:

```
token[k] = sum over c in {R,G,B}, i, j of  W[k, c, i, j] * P[c, i, j]
```

`widen_conv` in `train/sam3_rgbi.py` builds a new Conv2d with 4 input channels, weights (1024, 4, 14, 14) = 802,816 numbers. It copies the pretrained R, G, B slices unchanged and sets the NIR slice to **exactly zero**:

```
token[k] = sum over R,G,B (unchanged)  +  sum over i,j of  W[k, NIR, i, j] * P[NIR, i, j]
                                          `-- = 0 at step 0, because W[k, NIR] = 0
```

### 4.2 Why zero, and why it still learns

**Zero means no change at the start.** Whatever the NIR pixels are, the extra term is 0. So the 4-channel model computes exactly what pretrained SAM 3 computes, which we verified (maximum difference 0.0). The RGB and RGB+NIR runs therefore start from the same function. Any difference after training comes from what the model learned to do with NIR.

**We tested the alternative and rejected it.** Initialising the NIR slice as the mean of the R, G, B slices shifted the encoder output by up to 236 before any training, destroying the pretrained behaviour.

**A zero weight still gets a gradient.** The gradient of a weight is (gradient arriving at its output) × (its input). For the NIR slice:

```
dLoss / dW[k, NIR, i, j]  =  sum over all patches of  dLoss/dtoken[k]  *  P[NIR, i, j]
```

This depends on the NIR pixels, not on the weight's current value. So training can grow the NIR filters wherever NIR helps the loss.

### 4.3 How far the NIR filters can grow

The patch embedding is trained with 0.1 × the base learning rate (1e-5 instead of 1e-4), because every later layer depends on it. Adam moves each weight by at most about one learning rate per step (9.3). The learning rates over the whole schedule add up to about 1,000 × the base rate for 2,000 steps, 2,000 × for 4,000 steps and 6,000 × for 12,000 steps. So an NIR weight can reach at most about **0.01, 0.02 or 0.06**, and only if its gradient pointed the same way at every step. For comparison, the pretrained RGB weights have a mean absolute value of 0.027 (maximum 0.24). In the short runs the NIR filters cannot become larger than typical RGB weights, while in the 12k runs they can. This is an upper bound from the arithmetic, not a measurement. `bash run_train.sh diagnose` measures the actual filter sizes.

In the `rgb` arm, the 3-channel patch embedding is trained in the same way. That keeps the comparison fair: both arms can adapt their first layer, and only the NIR slice differs.

## 5. The NDVI adapter (arms `rgb_ndvi` and `rgbi_ndvi`)

### 5.1 What it computes

NDVI is the classic vegetation index. Plants reflect NIR strongly and absorb red, so NDVI is high on vegetation and low or negative on water and buildings. It is computed per pixel from the normalised 1008 × 1008 tensor (`ndvi_from_normalised`):

```
x   = image * 0.5 + 0.5            (undo the normalisation: values in [0, 1])
NDVI = (NIR - R) / (NIR + R + 0.0001)        (one channel, 1008 x 1008, values in [-1, 1])
```

The adapter (`NdviAdapter`, after VegSAM) then does three things:

1. **NDVI tokens:** a Conv2d(1 to 1024, 14 × 14, stride 14, with bias) turns the NDVI image into 72 × 72 tokens of width 1024, the same grid as the ViT. This runs once per image.
2. **One correction per block:** for block i, `P_i = shared( GELU( per_block_i(NDVI tokens) ) )`. `per_block_i` (1024 to 64) is specific to block i, and `shared` (64 to 1024) is the same for all 32 blocks. The 64-wide middle is a bottleneck that keeps the adapter small.
3. **Added after the block:** output of block i = block_i(x) + P_i.

| Piece | Shape | Parameters |
|---|---|---|
| NDVI patch embedding | Conv2d 1 to 1024, 14 × 14, with bias | 201,728 |
| per-block layers | 32 × Linear(1024 to 64) | 2,099,200 |
| shared layer | Linear(64 to 1024), **zero at start** | 66,560 |
| **Total** | | **2,367,488** |

### 5.2 Why it starts as a no-op, and what learns first

`shared` starts at all zeros, so P_i = 0 for every block at step 0, and the model is again exactly pretrained SAM 3 (verified: difference 0.0). Like the LoRA B matrix (6.3), this has a consequence for learning. At the first step, **only `shared` gets a gradient**. The layers before it get zero gradient, because their gradient has to pass back through `shared`'s zero weights. Once `shared` is non-zero, the per-block layers and the NDVI convolution start to learn too. This is also why the adapter has a higher learning rate (5 × the base, so 5e-4), a choice fixed in advance and not tuned.

### 5.3 The two adapter arms

- **`rgb_ndvi` (VegSAM-style):** the ViT reads only R, G, B. The NIR band reaches the model **only** as NDVI through the adapter. Compared with `rgb`, it shows what the NDVI route adds.
- **`rgbi_ndvi`:** NIR enters both as the 4th channel and through the adapter. Compared with `rgbi`, it shows whether NDVI adds anything once raw NIR is already in.

Only the adapter idea comes from VegSAM (Wu, Li & Hong, CVPRW 2026). Its resizing modulator, tree token and decoder are not used, and VegSAM puts LoRA (rank 4) only on q and v. So our arm is "VegSAM-style", not a reproduction.

## 6. LoRA: training a frozen ViT cheaply

### 6.1 The idea

Fine-tuning a 1024 × 1024 attention weight W means learning a change ΔW of 1,048,576 numbers. LoRA (low-rank adaptation, Hu et al. 2021) assumes that the useful change is "simple" and writes it as the product of two thin matrices:

```
y = W x + (alpha / r) * B (A x)        A: r x 1024,  B: 1024 x r
                                       r = 16, alpha = 16, so alpha / r = 1
effective weight = W + B A             (B A is 1024 x 1024, of rank at most 16)
```

W stays frozen. Only A and B are trained: 2 × 16 × 1024 = **32,768 numbers per projection**, 3.1 % of W. The change BA is never written into W; it is computed alongside it in every forward pass (`LoRALinear`).

### 6.2 Where

On all four attention projections (q, k, v, o) of all 32 ViT blocks: 4 × 32 = 128 LoRA pairs and **4,194,304 parameters**. LoRA on q and k changes *where* tokens look, and LoRA on v and o changes *what* they pass on. The MLPs (two thirds of each block's weights) have no LoRA. LoRA is not put on the DETR encoder or the decoder, because those are trained fully (section 8).

### 6.3 Initialisation, and why A learns one step late

A starts random, with values uniform in about ±1/32 (Kaiming-uniform, the same as a fresh linear layer). B starts at **zero**, so BA = 0 and the block is unchanged at step 0. The gradients are:

```
dLoss/dB = (alpha/r) * g (A x)^T      -- not zero: B learns from the first step
dLoss/dA = (alpha/r) * B^T g x^T      -- zero while B = 0: A starts learning from step 2
```

(g is the gradient arriving at the layer's output.) The random A gives B a fixed random 16-dimensional view of the input to start from. Once B is non-zero, A rotates that view towards what is useful.

The random numbers for A are drawn right after the model is re-seeded with the run seed. Widening the conv in the 4-channel arm happens before that point and cannot shift them. So `rgb_s0` and `rgbi_s0` have **identical LoRA starting values**.

### 6.4 Why rank 16

Rank 16 with α = 16 is a common default. It gives the ViT 4.19 M degrees of freedom, enough to adapt to aerial images and FLAIR's classes and small next to the 446 M frozen weights. It was **fixed before training and not tuned**. VegSAM uses rank 4 on q and v only. Neither a lower or higher rank nor LoRA on the MLPs was tested.

### 6.5 Was LoRA added later?

**No.** LoRA was part of the design from the start of the training experiment (17 October 2026). The first committed version of the training code (`train/sam3_rgbi.py`, commit 2dfbc24 of 8 November) already contains it, and all 4k and 12k results were trained with it. The project changed in two steps:

1. **September to October:** the few-shot comparison (SAM 1/2/3, 1-shot and 5-shot). No training at all, so no LoRA.
2. **From 17 October:** fine-tuning SAM 3 (RGB vs RGB+NIR) with LoRA + semantic head + widened patch embedding, all in from the beginning.

The NDVI adapter and the priority-class data focus were added later (18 November, commit 6e0f4c3). That later addition was the adapter, not LoRA.

## 7. SAM 3's semantic segmenter

### 7.1 Why the semantic head and not instance masks

SAM 3's main output is instances: separate masks with scores for "each conifer tree". FLAIR classes are mostly **areas** (a field, a lawn, a forest), not countable objects. In our few-shot experiment, frozen SAM 3 returned **no mask at all in 34 % of the episodes**. SAM 3 also has a semantic output (`semantic_seg`), one dense logit map per prompt, which gives a value for every pixel and fits "stuff" classes. We train and use that output.

### 7.2 How it decides, and what that means

The semantic head itself is a single 1 × 1 convolution with **257 parameters**, and the same one is used for all 12 classes. All class information comes from the **text prompt**, which is fused into the image features in the DETR encoder (3.7) and the decoder's prompt cross-attention (3.8). So the model answers one yes/no question per prompt: "is this pixel the thing named by this phrase?"

Two consequences follow:

- **Training is binary per prompt.** Each image is shown with 3 prompts: up to 2 classes present in it (each covering at least 0.5 % of the patch) and the rest absent (`sample_prompts`). The absent prompt teaches "say no when the class is not there". Without it, the model could learn to say yes to any phrase. With the priority focus, present priority classes are prompted first.
- **The test-time decision compares 12 separate yes/no answers.** The argmax picks the class whose answer is strongest at that pixel. That works when the 12 answers are on comparable scales. The training encourages this (every class is trained both present and absent), but nothing forces it exactly.

### 7.3 What training changes

The same model with the same 12 phrases and no training (the zero-shot reference) scored **0.18 mIoU**. After 4,000 steps it scored **0.61 (RGB) and 0.62 (RGB+NIR)** (technical report, section 5.1). Most of what SAM 3 needed was adaptation to the task. NIR adds about +0.01 on top of that.

The phrases also stay fixed during training. "Lawn" in SAM 3's vocabulary is not exactly FLAIR's "pervious surface". The trained DETR encoder learns to read each phrase the FLAIR way, so after training the phrase works as an identifier for the class more than as a description.

## 8. Why 16 M trainable parameters, and why these

### 8.1 The exact count (measured on the built models)

| Part | `rgb` | `rgbi` | `rgb_ndvi` | Why it is trained |
|---|---|---|---|---|
| Patch embedding | 602,112 | 802,816 | 602,112 | the only place NIR can enter as a channel; trained in all arms for fairness |
| LoRA (ViT) | 4,194,304 | 4,194,304 | 4,194,304 | adapts the 446 M frozen ViT cheaply |
| DETR encoder | 9,472,512 | 9,472,512 | 9,472,512 | where the class phrase meets the image; small (width 256) |
| Mask decoder, semantic path | 2,035,713 | 2,035,713 | 2,035,713 | makes the map; must learn FLAIR's "stuff" |
| NDVI adapter | 0 | 0 | 2,367,488 | the VegSAM-style NIR route |
| **Total trainable** | **16,304,641** | **16,505,345** | **18,672,129** | |
| ...of which never updated (unused decoder stage) | 590,592 | 590,592 | 590,592 | see 8.4 |
| Frozen (loaded, text encoder removed) | 474,803,765 | 474,803,765 | 474,803,765 | |

The semantic-path figure is the pixel decoder (1,771,776) + prompt cross-attention (263,168) + its LayerNorm (512) + semantic projection (257). The "16.5 M" in our other documents is the `rgbi` count.

### 8.2 The rule behind the choice

There is no single formula. Every pretrained part was put into one of four groups, using three questions: is it on the path to the semantic output, does it need to change for our task, and does training it fit in memory?

1. **Must be trained.** The **patch embedding**: without it, NIR has no way into the model as a channel. The **semantic path of the decoder**: it produces the output, and the task (12 area classes seen from above) is new.
2. **On the path, small, central to the task: trained fully.** The **DETR encoder** (9.47 M) is where "which class?" is decided. It has to learn what each phrase means in FLAIR, which SAM 3 never saw. At width 256, all of it fits in memory easily.
3. **On the path but too large: adapted with LoRA.** The **ViT** (446 M) holds most of what SAM 3 knows. Training it fully would need about 446 M × 16 bytes ≈ 7.1 GB just for the weights, their gradients and Adam's two running averages (see 8.3), before any activations. That is not possible on a 16 GB card that other students share. LoRA adapts it with 4.19 M numbers and leaves the pretrained knowledge intact.
4. **Frozen.** There are three reasons, listed below.

Why the frozen parts stay frozen:

- **Not on the semantic path:** the DETR decoder (11.6 M), geometry encoder (8.1 M), box scoring (1.2 M) and the instance-mask parts (0.26 M) never run, so they would never receive a gradient. Training them is impossible, not just unnecessary.
- **Constant input:** the text encoder (353.5 M) sees only 12 fixed phrases, so its output is 12 fixed tensors. Training it would add nothing that the trained DETR encoder cannot already absorb. Deleting it saves 1.4 GB.
- **On the path but frozen by choice (not tested):** the FPN neck (7.8 M), the position embedding (0.59 M) and the ViT's LayerNorms. They could have been trained. LoRA already changes the features they receive, and the decoder after them is trained. Training them is a reasonable variant that we did not run.

### 8.3 What the choice costs in memory

| What | Size |
|---|---|
| All weights in GPU memory (fp32; text encoder removed) | ≈ 491 M × 4 bytes ≈ 1.96 GB |
| Trainable weights: gradient + Adam's two averages (4 + 8 bytes each) | 16.5 M × 12 bytes ≈ 0.20 GB |
| Same if all of SAM 3 were trained (weights + gradient + Adam) | 840 M × 16 bytes ≈ 13.4 GB |
| Measured peak, training with 2 images per pass | 9.2 GB |

Most of the measured 9.2 GB is **activations**, the intermediate results kept for the backward pass. The DETR encoder's self-attention over 5,184 tokens alone would store about 0.4 GB per layer per prompt. This is why we use gradient checkpointing (9.4). Full training would need 13.4 GB before any activations, which does not fit.

### 8.4 An honest detail: 0.59 M "trainable" parameters never change

The rule for what is trained marks the **whole** pixel decoder as trainable, but its third stage never runs (3.8). Its 590,592 parameters have no gradient, so AdamW skips them (no update and no weight decay). The parameters that actually change are therefore **15.71 M** (`rgb`), **15.91 M** (`rgbi`) and **18.08 M** (`rgb_ndvi`). This is the same in every arm and does not affect any comparison. Only the headline count in our documents is 0.59 M too high.

## 9. How training updates the weights

### 9.1 One training item

Item k of a run (k = step × 8 + slot) is fully determined by the seed and k: `rng = default_rng([seed, k])` picks the patch, the rotation, the flip and the prompted classes. This happens in `TrainSchedule`. Nothing depends on the model or the number of channels, so **all arms of one seed see identical images, augmentations and prompts in identical order**. With the priority focus on, patches are drawn with replacement in proportion to their share of priority-class pixels (with a floor of 0.1).

The loader returns, for a micro-batch of 2 images:

- `x` (2, 4, 512, 512), the image;
- `cls` (2, 3), the 3 prompted class indices per image;
- `target` (2, 3, 512, 512), one 0/1 mask per prompt;
- `valid` (2, 512, 512), pixels with a FLAIR label.

### 9.2 Forward and loss

The forward pass runs as in section 3 under **bf16 autocast**: the big matrix multiplications run in 16-bit brain-float, while the weights stay stored in 32-bit. The result is logits (2, 3, 288, 288). These are converted to fp32, upsampled to 512 × 512, and scored with two losses that look at different things:

```
BCE  = mean over valid pixels and prompts of  -[ t*log(sigmoid(z)) + (1-t)*log(1-sigmoid(z)) ]
Dice = mean over (image, prompt) of  1 - (2*sum(p*t) + 1) / (sum(p) + sum(t) + 1)
       with p = sigmoid(z), the predicted probability
loss = BCE + Dice
```

- **BCE** judges every pixel on its own. Its gradient with respect to a logit is simply p − t: push up where the class is, push down where it is not.
- **Dice** judges each mask as a whole (overlap ÷ size). That way a small class, such as a pond in a large patch, counts as much as a big one.
- **For an absent prompt** (t = 0 everywhere), Dice becomes 1 − 1 / (Σp + 1). It is minimised only when the predicted mask is empty, which teaches "say no".

### 9.3 Backward: where the gradient goes

`loss.backward()` applies the chain rule from the loss back to every trained number, in reverse order:

1. semantic projection, pixel decoder (2 stages), prompt cross-attention (decoder);
2. the 6 DETR-encoder layers;
3. into the FPN maps and through the **frozen** neck. Frozen weights still pass the gradient on to their input; they just do not store a gradient for themselves;
4. back through all 32 ViT blocks, from block 31 to block 0. In each block, the gradient reaches the LoRA A and B matrices of q, k, v and o, and the adapter's `shared` and `per_block_i` layers in the `_ndvi` arms;
5. finally the patch embedding, including the NIR slice (formula in 4.2).

The text features are constants, so nothing flows into them. To reach the patch embedding and the LoRA matrices of the early blocks, the gradient has to cross the entire 446 M-parameter ViT. Frozen layers do not compute a gradient for their own weights, only for their input, but that still has to be done for every layer. So the backward pass stays expensive, even though only 2 % of the weights are trained.

### 9.4 Gradient checkpointing

Normally the forward pass keeps every intermediate result for the backward pass, and at 5,184 tokens that does not fit. With checkpointing, each of the 32 ViT blocks and 6 DETR-encoder layers keeps **only its input**. During the backward pass, the block's forward is run again to recover what is needed, and then its gradient is computed. Memory drops a lot, at the cost of running each forward a second time (a typical cost is about a third more compute; we did not measure it separately). `transformers` refuses to switch this on for SAM 3's vision model, so `train/sam3_rgbi.py` wraps each layer itself. The NDVI adapter's addition sits outside the checkpointed part, so it is not recomputed.

### 9.5 From gradients to an update: one optimizer step

```
for each of 4 micro-batches (2 images x 3 prompts):      # 8 images, 24 masks per step
    loss = BCE + Dice;  (loss / 4).backward()             # gradients ADD UP across the 4
set learning rates for this step (schedule, x0.1 patch embedding, x5 NDVI adapter)
clip: if the norm of ALL trainable gradients together > 1.0, scale them all down to norm 1.0
AdamW update of every trainable parameter (below);  set gradients to zero
```

Dividing by 4 makes the summed gradient equal to the average over 8 images. So 2 × 4 and 1 × 8 (used on busier GPUs) give the same update, and the experiment does not depend on how much memory was free.

**AdamW**, for each trained number θ with gradient g, at step t (PyTorch defaults β₁ = 0.9, β₂ = 0.999, ε = 1e-8; weight decay 1e-4):

```
m = 0.9   * m + 0.1   * g           running average of the gradient (direction)
v = 0.999 * v + 0.001 * g^2         running average of its square (typical size)
m_hat = m / (1 - 0.9^t),  v_hat = v / (1 - 0.999^t)        correct the start-up bias
theta = theta - lr * ( m_hat / (sqrt(v_hat) + 1e-8)  +  0.0001 * theta )
```

What this means in practice:

- **The step size is set by lr, not by the size of the gradient.** m_hat / √v_hat is about ±1 when the gradient keeps pointing the same way and smaller when it flips sign. At step 1 it is exactly ±1, so every number with a non-zero gradient moves by one learning rate. This is why zero-initialised parts (LoRA B, the adapter's `shared`, the NIR filters) start to move right away, and why the bound in 4.3 holds.
- **Weight decay** pulls every weight slightly towards 0 at each step (1e-4 × lr × θ). It is tiny here.
- **Parameters with no gradient** (the unused decoder stage) are skipped entirely.

### 9.6 The learning-rate schedule

| Step | Base lr (LoRA, DETR encoder, decoder) | Patch embedding (× 0.1) | NDVI adapter (× 5) |
|---|---|---|---|
| 0 | 5e-7 (warm-up starts) | 5e-8 | 2.5e-6 |
| 199 | 1e-4 (warm-up ends) | 1e-5 | 5e-4 |
| half-way | ≈ 5e-5 | ≈ 5e-6 | ≈ 2.5e-4 |
| last | ≈ 0 | ≈ 0 | ≈ 0 |

The warm-up is linear over 200 steps, because the very first steps, with fresh Adam averages, are the most erratic. After that the rate follows a cosine curve down to 0, so the last steps make only fine adjustments. The schedule is fixed in advance, with no early stopping and no model selection on held-out data.

### 9.7 How much data a run sees

| Run | Optimizer steps | Image draws (× 8) | Masks (× 3 prompts) | Compared with 37,900 training patches |
|---|---|---|---|---|
| fast batch | 2,000 | 16,000 | 48,000 | 0.42 passes |
| first runs | 4,000 | 32,000 | 96,000 | 0.84 passes |
| long runs | 12,000 | 96,000 | 288,000 | 2.5 passes |

The 4k-step runs saw each training patch less than once on average, and the fast batch sees fewer than half of them. Results from the fast batch are therefore an early snapshot, not a converged model.

### 9.8 Saving and resuming

Every 250 steps or 10 minutes, the trainable weights, Adam's averages and the step number are saved (`last.pt`). Frozen weights are never saved, because they come from the public SAM 3 checkpoint. A run killed by someone else's memory use resumes from there. Since item k depends only on (seed, k), it sees exactly the data it would have seen anyway. At the end, `final.pt` holds only the trained parameters: about 16.5 M numbers instead of 840 M.

## 10. What is verified, and what is a choice

**Verified on the real SAM 3 weights:**

- **Zero start:** the 4-channel and adapter models give the same output as pretrained SAM 3 (difference 0.0).
- **Forward pass:** our forward equals `Sam3Model(...).semantic_seg`.
- **Parameter counts:** all counts in this document.
- **Unused parts:** the decoder's third stage and the DETR decoder never run.
- **Gradients:** they reach every trained part with checkpointing on.

**Choices fixed before training and not tuned:**

- LoRA rank 16 on q, k, v and o;
- the base learning rate and the multipliers (× 0.1 patch embedding, × 5 adapter);
- 3 prompts per image, 2 positive at most;
- the class phrases;
- freezing the neck and position embedding;
- the adapter bottleneck of 64;
- the number of steps.

A different choice could change both arms' numbers. Because every arm uses the same choices, the comparison between arms stays fair.

**Calculations, not measurements:**

- the NIR-filter growth bound in 4.3;
- the memory figures for full training in 8.3.

## Glossary

- **Token:** the 1024-number vector that represents one 14 × 14 patch inside the ViT.
- **ViT (vision transformer):** a stack of blocks in which tokens exchange information through attention.
- **Attention:** each token builds a weighted average of other tokens' values, weighted by how well its query matches their keys.
- **Windowed vs global attention:** windowed attention looks only inside 24 × 24 blocks of tokens; global attention looks at all 5,184.
- **Residual connection:** a layer's input is added to its output, so a layer only has to learn a change.
- **FPN:** feature pyramid network, the same features at several resolutions.
- **DETR encoder:** SAM 3's fusion module, where image tokens attend to each other and to the prompt's text tokens.
- **LoRA:** a trainable low-rank change B·A added beside a frozen weight.
- **NDVI:** (NIR − R) / (NIR + R), high on vegetation.
- **Logit:** a raw score before the sigmoid. Positive means yes, negative means no.
- **BCE / Dice:** pixel-wise and overlap-based segmentation losses.
- **AdamW:** an optimizer that scales each update by running gradient statistics, with decoupled weight decay.
- **Gradient checkpointing:** saving memory by recomputing intermediate results during the backward pass.
- **bf16 autocast:** running the large matrix products in 16-bit precision while the weights stay in 32-bit.
- **Arm:** one model variant in the comparison (`rgb`, `rgbi`, `rgb_ndvi`, `rgbi_ndvi`).
