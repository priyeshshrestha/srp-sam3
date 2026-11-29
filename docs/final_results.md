# Final results: does SAM 3 get better with near-infrared?
Group 7 · SRP 2025/26 · results of 29 November 2026 · every number comes from our runs on the cluster (12 training runs, all evaluated on the full official test set) or from IGN's published models run by us on the same images; nothing is estimated unless it says so

## At a glance

- **NIR helps SAM 3, by a small but very reliable amount.** Giving SAM 3 the near-infrared band raises the mIoU from 0.622 to 0.631 (+0.0095, 95% CI [+0.0082, +0.0108]). Every one of the 3 training seeds gains, and the gain appears in 15 of the 16 test regions.
- **The gain comes from the NIR information itself, not from extra model capacity.** We fed the same NDVI adapter an index computed from visible colours only. That control gains nothing (−0.0002, not significant), while the NDVI version gains +0.0080. The difference between the two, +0.0082 [+0.0069, +0.0094], is the effect of NIR.
- **Both ways of adding NIR work; the simple one is slightly better.** NIR as a 4th input channel beats the NDVI adapter by 0.0015 [0.0004, 0.0025]. It is also steadier across seeds and regions.
- **The gain is in vegetation.** Coniferous forest +0.057 IoU, deciduous +0.021, herbaceous vegetation +0.017. Buildings, roads and water hardly change.
- **SAM 3 with NIR is close to IGN's dedicated FLAIR-HUB model.** On IGN's own official test set it is 0.006 mIoU behind over all 12 classes, and slightly **ahead** on the vegetation and water classes (+0.0045). It was trained on a quarter of IGN's training data.
- **Several first impressions from the short "fast" batch (27 Nov update) did not hold.** The NDVI adapter's large lead (+0.052), the vineyard loss and the pervious-surface collapse all disappeared in the full runs (section 7). Only the long, paired, multi-seed runs in this report are final.

## 1. The question and the setup

**The question.** Does SAM 3, a large pretrained segmentation model, map land cover and vegetation better when it also gets the near-infrared (NIR) band? Our target data, EU drone imagery, has R, G, B and NIR, but no height. NIR matters because healthy plants reflect it strongly, so it separates vegetation types that look alike in colour.

**The data: FLAIR-HUB.** Aerial images of France at 20 cm per pixel, with four bands (R, G, B, NIR) and a land-cover label for every pixel. We evaluate the 12 land-cover classes listed in section 4.

- **Training:** 37,900 patches (512 × 512 pixels) from 21 regions.
- **Test:** 50,700 patches from 16 *other* regions. Test regions are never seen in training.
- A "region" (or domain) is one French department flown in one year, for example D085_2019.
- **This is exactly IGN's official FLAIR-HUB test set.** We checked IGN's published split files: the same 16 regions and the same 50,700 patches, and none of these regions appears in IGN's training or validation data.

**The model.** SAM 3 (840 million parameters), fine-tuned with LoRA and its built-in semantic segmentation head. About 16–19 million parameters are trained, the rest stays frozen. The companion document "How our model works" (Group7_Model_Explained.pdf) explains every part in detail.

**The four variants ("arms").** They differ **only** in how NIR enters the model:

| Arm | What the model gets | Trainable parameters |
|---|---|---|
| RGB | R, G, B only (the baseline) | 16,304,641 |
| RGB + NIR channel | R, G, B **and NIR as a 4th input channel**. The new NIR filters start at zero, so at step 0 this model is exactly the RGB model | 16,505,345 |
| RGB + NDVI adapter | R, G, B for the main network; **NIR enters only as NDVI** = (NIR − R) / (NIR + R), through a small adapter that adds a correction inside each of SAM 3's 32 transformer blocks (idea from VegSAM) | 18,672,129 |
| RGB + visible-index adapter (control) | **the same adapter, fed NGRDI** = (G − R) / (G + R), an index computed from visible colours only. **No NIR at all** | 18,672,129 |

**Why the control arm matters.** The NDVI adapter adds 2.37 million trainable parameters and gets a higher learning rate. If it helps, that could be because of the NIR information, or just because the model got bigger. The control has exactly the same adapter, size, starting weights and learning rate, but no NIR. So:

- if the control gains as much as the NDVI adapter, the benefit is the adapter's extra capacity;
- if the control gains nothing, the benefit is the NIR information.

**What is identical in all arms.** For a given seed, every arm sees the same training images in the same order, with the same augmentations, the same class prompts and the same starting weights. The code refuses to mix runs made with different settings. Any difference between arms therefore comes from the input, not from luck in the training data.

**Training settings (all 12 runs).**

- 12,000 training steps with 8 images per step: 96,000 images, about 2.5 passes over the training set;
- learning rate 0.0001, LoRA rank 16, 3 class prompts per image;
- **3 seeds** per arm (0, 1, 2), so we can see how much results vary between training runs;
- no training-data focus: every training patch is equally likely (the fast batch used a focus, see section 7).

**How we score.**

- **IoU** of a class: the overlap between the predicted and the true area of that class, divided by their union. 1 is perfect, 0 is no overlap.
- **mIoU:** the average IoU over the 12 classes. The pixels are pooled over all 50,700 test images first, so large and small images count by their pixels.
- **Priority classes:** water, coniferous, deciduous, brushwood and herbaceous vegetation, the classes most relevant to biodiversity.
- **Δ (difference):** always *paired*. Both models are scored on the same test images, so image difficulty cancels out.
- **95% CI (confidence interval):** we re-draw the 50,700 test images 1,000 times at random (bootstrap) and take the middle 95% of the differences. If the interval excludes 0 (marked *), the difference is not explained by which test images happened to be in the test set. It does **not** cover training randomness; that is what the 3 seeds are for.

## 2. Main result

![Figure 1. mIoU of every model on the same 50,700 test images. Each SAM 3 arm was trained three times (seeds 0, 1, 2); open circles are the single runs, the filled circle their mean. IGN's models are single published models.](docs/fig/final_overview.png){full}

| Model | mIoU per seed (0, 1, 2) | mIoU, mean ± sd | pixel accuracy |
|---|---|---|---|
| SAM 3, RGB | 0.6244, 0.6237, 0.6178 | 0.6220 ± 0.0030 | 0.762 |
| SAM 3, RGB + visible-index adapter (control) | 0.6237, 0.6225, 0.6191 | 0.6218 ± 0.0020 | 0.763 |
| SAM 3, RGB + NDVI adapter | 0.6321, 0.6299, 0.6279 | 0.6300 ± 0.0017 | 0.770 |
| **SAM 3, RGB + NIR channel** | 0.6310, 0.6315, 0.6318 | **0.6314 ± 0.0003** | 0.772 |
| IGN Swin-B UPerNet, RGB (reference) | one model | 0.6345 | 0.769 |
| IGN Swin-B UPerNet, NIR-R-G (reference) | one model | 0.6368 | 0.776 |

Two things are visible before any statistics:

- **The two NIR arms are clearly above the two arms without NIR.** The worst NIR run (0.6279) is better than the best run without NIR (0.6244).
- **The NIR channel model is remarkably stable.** Its three seeds lie within 0.0008 of each other; the RGB seeds spread over 0.0066.

## 3. The four questions, answered with paired comparisons

![Figure 2. Paired differences in mIoU with 95% confidence intervals (3 seeds pooled, 50,700 test images). Blue: the interval excludes zero. Grey: not significant.](docs/fig/final_deltas.png){full}

| Question | Comparison | Δ mIoU | 95% CI | per seed (0, 1, 2) |
|---|---|---|---|---|
| 1. Does NIR help? | NIR channel − RGB | **+0.0095** * | [+0.0082, +0.0108] | +0.0066, +0.0078, +0.0140 |
| 2. Does NIR through the NDVI adapter help? | NDVI adapter − RGB | **+0.0080** * | [+0.0067, +0.0093] | +0.0077, +0.0062, +0.0101 |
| 3a. Does the adapter help without NIR? | control − RGB | −0.0002 | [−0.0010, +0.0006] | −0.0007, −0.0012, +0.0013 |
| 3b. Is the adapter's gain due to NIR? | NDVI adapter − control | **+0.0082** * | [+0.0069, +0.0094] | +0.0084, +0.0074, +0.0088 |
| 4. Which NIR route is better? | NDVI adapter − NIR channel | **−0.0015** * | [−0.0025, −0.0004] | +0.0011, −0.0016, −0.0039 |

(The per-seed values are differences of the per-seed mIoUs; the pooled Δ is computed from the combined pixel counts, so it is not exactly their average.)

**1. NIR helps.** +0.0095 mIoU, positive in all three seeds, with an interval far from zero. In relative terms this is about 1.5% better mIoU. It is small because most classes (buildings, roads, water) are already easy from colour alone; the gain is concentrated in vegetation (section 4).

**2. The NDVI adapter helps too,** +0.0080, again positive in every seed.

**3. The gain comes from NIR, not from the adapter.** This is the key result of the control arm.

- The control adapter, which sees no NIR, changes nothing: −0.0002, with an interval centred on zero. Its seeds scatter around zero (−0.0007, −0.0012, +0.0013).
- The NDVI adapter beats the control by +0.0082 in every seed (+0.0084, +0.0074, +0.0088).
- The two adapters are identical except for the index they compute. So the adapter's 2.37 million extra parameters do not, by themselves, make SAM 3 better. **The information in the NIR band does.**

**4. NIR as a 4th channel is slightly better than NIR through the NDVI adapter.** The difference is small (0.0015) and not the same in every seed (seed 0 favours the adapter). But the channel route also:

- varies less between seeds (sd 0.0003 against 0.0017);
- helps in more regions (15 of 16 against 12 of 16, section 5);
- helps more classes (bare soil, agricultural land and herbaceous vegetation gain more, section 4);
- is simpler: one widened input layer instead of an adapter in 32 blocks.

A likely reason: NDVI compresses NIR and red into one number per pixel. The 4th channel gives the model the raw NIR value and lets it learn its own combinations with all three colours.

## 4. Where does NIR help? Results per class

![Figure 3. Change in IoU per class against the RGB model, with 95% confidence intervals (3 seeds pooled). Blue: NIR as 4th channel. Orange: NDVI adapter. Green: the visible-index control without NIR.](docs/fig/final_per_class.png){full}

| Class | RGB (IoU) | NIR channel − RGB | NDVI adapter − RGB | control − RGB | NDVI adapter − control |
|---|---|---|---|---|---|
| building | 0.841 | −0.003 * | −0.001 | +0.000 | −0.001 * |
| pervious surface | 0.573 | +0.001 | −0.000 | +0.001 | −0.001 |
| impervious surface | 0.754 | +0.002 * | +0.002 * | +0.001 * | +0.001 * |
| bare soil | 0.655 | +0.009 * | +0.002 | −0.002 | +0.005 |
| water | 0.887 | +0.001 | −0.002 | −0.002 | +0.000 |
| **coniferous** | 0.581 | **+0.057** * | **+0.051** * | +0.002 * | **+0.049** * |
| **deciduous** | 0.699 | **+0.021** * | **+0.022** * | +0.003 * | **+0.019** * |
| brushwood | 0.324 | +0.004 * | +0.003 * | +0.001 * | +0.002 * |
| vineyard | 0.748 | +0.000 | +0.008 * | −0.001 | +0.009 * |
| **herbaceous vegetation** | 0.514 | **+0.017** * | +0.006 * | −0.001 | +0.007 * |
| agricultural land | 0.551 | +0.008 * | −0.001 | −0.001 | −0.000 |
| plowed land | 0.336 | −0.004 | +0.004 | −0.005 * | +0.009 * |

Marked with *: the 95% interval excludes zero.

- **Forest gains most.** Coniferous forest improves by +0.057 IoU (from 0.581 to 0.638), deciduous forest by +0.021. Conifers and broadleaf trees reflect NIR very differently, which RGB cannot show; this is the textbook use of NIR, and it is the largest and most reproducible effect we have seen in every experiment.
- **Grassland and fields gain with the NIR channel.** Herbaceous vegetation +0.017 and agricultural land +0.008. The NDVI adapter gains less here (+0.006, −0.001).
- **The control gains almost nothing anywhere.** Its largest change is +0.003 (deciduous). The last column shows the NDVI adapter's advantage over it lining up with the classes where NIR is physically informative.
- **Non-vegetation classes don't change.** Buildings lose a little with the NIR channel (−0.003), roads and water stay level. NIR adds little to separate man-made surfaces.
- **The hard classes stay hard.** Brushwood (0.32) and plowed land (0.34) are low for every model, including IGN's (section 6). Their boundaries are fuzzy even for human annotators.

## 5. Results per test region

Each test region is one department flown in one year, with its own camera, date and light. The table shows the paired differences per region (3 seeds pooled); * = the 95% interval excludes zero.

| Region | test images | RGB mIoU | NIR channel − RGB | NDVI adapter − RGB | control − RGB | NDVI adapter − control |
|---|---|---|---|---|---|---|
| D012_2019 | 2,625 | 0.608 | +0.009 * | +0.020 * | +0.011 | +0.009 * |
| D015_2020 | 3,500 | 0.567 | +0.002 | −0.012 * | −0.010 * | −0.002 |
| D022_2021 | 2,775 | 0.604 | +0.008 * | −0.007 * | −0.000 | −0.007 * |
| D026_2020 | 5,025 | 0.601 | +0.007 * | +0.008 * | +0.001 | +0.007 * |
| D036_2020 | 1,975 | 0.590 | +0.018 * | +0.021 * | +0.007 * | +0.013 * |
| D061_2020 | 2,675 | 0.634 | +0.010 * | +0.015 * | +0.004 | +0.012 * |
| D064_2021 | 2,225 | 0.544 | +0.001 | +0.005 | −0.007 * | +0.012 * |
| D068_2021 | 2,450 | 0.664 | +0.017 * | +0.021 * | +0.002 | +0.019 * |
| D069_2020 | 4,900 | 0.596 | +0.005 * | +0.007 * | +0.001 | +0.006 * |
| D071_2020 | 3,500 | 0.614 | +0.001 | −0.003 | +0.001 | −0.004 |
| D073_2022 | 1,250 | 0.533 | +0.015 | +0.012 * | +0.001 | +0.011 |
| D075_2021 | 2,300 | 0.463 | +0.012 * | +0.012 * | +0.002 | +0.010 * |
| D076_2019 | 3,275 | 0.543 | +0.004 | +0.004 | +0.001 | +0.003 |
| D083_2020 | 5,300 | 0.537 | +0.018 * | +0.017 * | +0.002 | +0.016 * |
| D084_2021 | 3,450 | 0.579 | +0.015 * | +0.018 * | +0.000 | +0.017 * |
| D085_2019 | 3,475 | 0.607 | −0.015 | −0.019 * | −0.002 | −0.016 |

| Comparison | regions with a gain | clearly positive (*) | clearly negative (*) |
|---|---|---|---|
| NIR channel − RGB | 15 of 16 | 10 | 0 |
| NDVI adapter − RGB | 12 of 16 | 10 | 3 (D015, D022, D085) |
| control − RGB | 12 of 16 | 1 | 2 (D015, D064) |
| NDVI adapter − control | 12 of 16 | 10 | 1 (D022) |

What the regions show:

- **The NIR channel is the most consistent route.** It gains in 15 of 16 regions and loses clearly in none.
- **Where the NDVI adapter loses, the cause differs by region.**
  - In **D015_2020** the control loses just as much (−0.010) as the NDVI adapter (−0.012), and NDVI against control is level (−0.002). So the adapter itself, not NIR, is the problem there.
  - In **D022_2021** the loss is specific to NDVI (−0.007 against the control). This region was flown in October (median date of our sample: 9 October 2021), when leaves change colour and NDVI drops. But the other October region, D064_2021, gains +0.012 from NDVI, so the season alone doesn't explain it.
- **D085_2019 is the only region where both NIR routes lose** (−0.015 and −0.019). In our radiometry check (27 Nov update, section 5.2), D085_2019 had the brightest NIR of all regions: its roads have a NIR/red ratio of 1.02, the highest we measured (the lowest region is at 0.36). A region whose NIR is recorded on an unusual scale is exactly where a model that learned to rely on NIR could be misled. This is one region, so it is a hypothesis, not a proof, but it is the most relevant warning for the drone transfer (section 8).

This table describes the results; with 16 regions and 4 comparisons it is not corrected for multiple testing.

## 6. Comparison with IGN's own FLAIR-HUB models

**Why.** So far SAM 3 could only be compared with itself. IGN, the French mapping agency that made FLAIR-HUB, publishes trained segmentation models. Running them on our test images shows how good fine-tuned SAM 3 is compared with a specialist built for exactly this data, and whether NIR helps the specialist too.

**The models.** Swin-Base encoder with an UPerNet decoder (89.4 million parameters), trained fully supervised by IGN on all 152,225 official training patches, four times our 37,900. They are the "aerial imagery only" baselines of the FLAIR-HUB paper. Licence: etalab-2.0 (attribution to IGN).

- **IGN RGB** reads R, G, B.
- **IGN NIR-R-G** reads NIR, R, G: **NIR replaces blue**. It is not RGB+NIR, but it gives IGN's own "with NIR vs without NIR" comparison.

**How we made it fair.**

- **Same images:** all 50,700 test images, IGN's official test set. None of the test regions is in IGN's training data (checked against IGN's split files), so IGN's models had no unfair advantage.
- **Same classes:** IGN's models choose among 15 classes. We let them choose only among our 12. Their unrestricted choice would have been different on only 0.05% (RGB) and 0.08% (NIR-R-G) of the pixels.
- **Correctly loaded:** our loader takes every weight from IGN's file and refuses any mismatch. On the same inputs, our version gives exactly the same output as IGN's own code (maximum difference 0.0).
- **Same scoring code** as for our runs.
- Our arms here are **seed 0** (the comparison script takes one run per model). Seed 0 is close to its 3-seed mean in every arm (section 2).

| Model | mIoU, 12 classes | mIoU, priority classes | pixel accuracy |
|---|---|---|---|
| SAM 3, RGB (seed 0) | 0.6244 | 0.6037 | 0.765 |
| SAM 3, RGB + NIR channel (seed 0) | 0.6310 | **0.6230** | 0.774 |
| SAM 3, RGB + NDVI adapter (seed 0) | 0.6321 | 0.6199 | 0.772 |
| SAM 3, visible-index control (seed 0) | 0.6237 | 0.6050 | 0.766 |
| IGN, RGB | 0.6345 | 0.6059 | 0.769 |
| IGN, NIR-R-G | **0.6368** | 0.6185 | 0.776 |

| Paired difference | Δ mIoU, 12 classes | Δ mIoU, priority classes |
|---|---|---|
| IGN NIR-R-G − IGN RGB (NIR in IGN's model) | +0.0023 [−0.0001, +0.0046] | **+0.0126** [+0.0105, +0.0146] * |
| SAM 3 RGB − IGN RGB | −0.0101 [−0.0127, −0.0077] * | −0.0022 [−0.0048, +0.0002] |
| SAM 3 NIR channel − IGN NIR-R-G | −0.0058 [−0.0084, −0.0034] * | **+0.0045** [+0.0022, +0.0067] * |
| SAM 3 NDVI adapter − IGN NIR-R-G | −0.0047 [−0.0074, −0.0021] * | +0.0014 [−0.0007, +0.0037] |
| SAM 3 NDVI adapter − SAM 3 control | +0.0084 [+0.0069, +0.0099] * | +0.0149 [+0.0130, +0.0169] * |

| Class | SAM 3 RGB | SAM 3 NIR channel | SAM 3 NDVI adapter | IGN RGB | IGN NIR-R-G |
|---|---|---|---|---|---|
| building | 0.840 | 0.838 | 0.841 | 0.839 | 0.841 |
| pervious surface | 0.575 | 0.573 | 0.574 | 0.570 | 0.572 |
| impervious surface | 0.756 | 0.755 | 0.757 | 0.751 | 0.758 |
| bare soil | 0.663 | 0.666 | 0.668 | **0.697** | 0.682 |
| water | 0.893 | 0.888 | 0.887 | 0.901 | **0.904** |
| coniferous | 0.580 | **0.638** | 0.635 | 0.589 | 0.626 |
| deciduous | 0.700 | **0.722** | **0.722** | 0.701 | 0.717 |
| brushwood | 0.321 | **0.328** | **0.328** | 0.310 | 0.302 |
| vineyard | 0.752 | 0.743 | 0.761 | **0.789** | 0.778 |
| herbaceous vegetation | 0.524 | 0.539 | 0.528 | 0.529 | **0.544** |
| agricultural land | 0.556 | 0.562 | 0.555 | 0.566 | **0.571** |
| plowed land | 0.332 | 0.321 | 0.331 | **0.373** | 0.348 |

(Per-class values for seed 0 of our arms; bold = best of the five.)

**What it means.**

1. **SAM 3 with NIR is almost as good as IGN's specialist overall, and better on vegetation.**
   - Over all 12 classes, it is 0.006 behind IGN's NIR model.
   - On the priority classes, it is 0.0045 **ahead**, with an interval above zero.
   - It leads on coniferous (0.638 vs 0.626), deciduous (0.722 vs 0.717) and brushwood (0.328 vs 0.302).
   - This with a quarter of IGN's training data and only about 2% of SAM 3's parameters trained.
2. **IGN's lead is in farmland and soil.** Bare soil (0.697 vs 0.666), vineyard (0.789 vs 0.743) and plowed land (0.373 vs 0.321). These classes depend on field textures and patterns that four times more training data probably teaches better.
3. **NIR helps both models in the same places, but helps SAM 3 more overall.**

   | NIR effect (with NIR − without) | coniferous | deciduous | herbaceous | vineyard | bare soil | 12-class mIoU |
   |---|---|---|---|---|---|---|
   | IGN (NIR-R-G − RGB, blue dropped) | +0.037 * | +0.017 * | +0.015 * | −0.011 * | −0.015 * | +0.0023 (n.s.) |
   | SAM 3 (NIR channel − RGB, 3 seeds) | +0.057 * | +0.021 * | +0.017 * | +0.000 | +0.009 * | +0.0095 * |

   Two very different models, trained in different ways, agree that NIR helps forest and grassland. In IGN's model NIR also costs vineyard, bare soil and plowed land; SAM 3 keeps blue and doesn't pay that price. That difference is plausibly *because* IGN drops blue to make room for NIR, while SAM 3 gets NIR in addition to all three colours.

**Caveat.** This compares "model + training recipe", not architectures alone. IGN used four times more data and its own schedule, augmentation and loss.

## 7. What changed since the 27 November update

The 27 Nov update reported a short "fast" batch: 1 seed, 2,000 training steps, a training-data focus on the priority classes, and a 2,000-image test subset. It was meant as a quick first look. The full runs corrected several of its findings:

| Finding in the fast batch (27 Nov) | Full runs (this report) | Why it changed |
|---|---|---|
| NDVI adapter − RGB: **+0.052** | **+0.008** | More than half of the fast gain came from one class, pervious surface, which collapsed under the focus (next row) |
| Pervious surface collapsed in the RGB model (IoU 0.002) | 0.573 in every arm; IGN 0.570 | The focus was the cause, as suspected. Without it the class is learned normally |
| NDVI adapter beats the NIR channel: +0.039 | The NIR channel is ahead: −0.0015 for the adapter | Same as above: single seed, focus, short run |
| NIR costs vineyard (SAM 3 −0.094, IGN −0.052) | SAM 3 0.000; IGN −0.011 on all images | Small test subset with few vineyard pixels, plus the focused training; on all images the effect is gone for SAM 3 and small for IGN |
| SAM 3 far behind IGN: −0.11 to −0.13 mIoU | −0.006 to −0.010 | 2,000 steps were simply far too short |
| D085_2019 gained from NIR (+0.031) | D085_2019 loses (−0.015) | 121 test images in the subset against 3,475 now |
| Coniferous gains with NIR (+0.046) | +0.057 | **Confirmed**: the one effect that was stable throughout |

**Lesson.** A single short, focused run on a small test subset can be wrong not only in size but also in direction. Only the long runs with several seeds, paired with each other and scored on the full test set, are the result of this project. The fast batch remains useful as a pipeline check and for the pervious-surface diagnosis.

## 8. What the predictions look like

The report program picks example images **by fixed rules**, never by hand: among the 28,210 test images that contain at least 3 classes covering at least 5% each, it takes the images where NIR helped most, hurt most, where both models are good, and where both fail (seed 0). These are deliberately extreme cases, not typical ones. Two of them:

![Figure 4. Where NIR helped most (region D076_2019). The lower field is labelled agricultural land. In the colour image it looks like bare soil, and the RGB model calls it plowed land (khaki, mIoU 0.364). The NIR-channel model labels it correctly (0.903). The NDVI adapter is in between (0.671); the visible-index control, without NIR, makes the RGB model's mistake (0.467).](docs/fig/final_example_nir_helped.png){full}

![Figure 5. Where NIR "hurt" most (region D071_2020). The RGB model labels the large field correctly as plowed land (0.931); the NIR-channel model calls it agricultural land (0.323). But the visible-index control, which never sees NIR, makes exactly the same mistake (0.321). So this is run-to-run variation between two similar-looking classes, not damage done by NIR.](docs/fig/final_example_variation.png){full}

Figure 5 shows why the control arm is useful beyond the headline: without it, this image would look like evidence that NIR can mislead the model.

The images come from FLAIR-HUB (IGN, licence etalab-2.0).

## 9. Conclusions

1. **Yes, SAM 3 gets better with NIR.** The gain is small overall (+0.0095 mIoU) but extremely consistent: every seed, 15 of 16 regions, and a control experiment showing it comes from the NIR information itself.
2. **For vegetation mapping, the gain is what matters.** Forest classes gain +0.02 to +0.06 IoU, and on the vegetation and water classes SAM 3 with NIR beats IGN's dedicated FLAIR-HUB model.
3. **The simple route is the best route.** Adding NIR as a 4th input channel, starting from zero, is slightly better, steadier and simpler than the VegSAM-style NDVI adapter. **For the EU drone stage we recommend the 4th-channel model.**
4. **A big pretrained model plus a small fine-tune is competitive.** Training about 2% of SAM 3's parameters on a quarter of the data brings it within 0.006 mIoU of a specialist trained from all of FLAIR-HUB.
5. **The main risk for the drone transfer is how NIR is recorded.** On the same surface (roads), FLAIR's own flight campaigns differ about 3× in how bright NIR is relative to red, and the region with the most unusual NIR (D085_2019) is the only region where both NIR routes lost. A new drone camera will record NIR on yet another scale.

## 10. Limits

- **Three seeds** per arm. Enough to see that the gains are consistent, not enough for a precise estimate of seed-to-seed variation.
- **The intervals cover test-image sampling only.** Training randomness is judged from the per-seed results.
- **The IGN comparison uses seed 0 of our arms** and compares model + training recipe, not architectures.
- **One dataset (France, 20 cm aerial images, 2019–2022).** The drone data will have a different resolution, camera and NIR scale.
- **The per-region tables are descriptive.** 16 regions and several comparisons, no correction for multiple testing; the D085_2019 explanation is a hypothesis.
- **We did not tune anything per arm.** All arms use the same learning rate and schedule; an arm might improve with its own tuning. This is fair (no arm got extra help) but means the differences are for this recipe.

## 11. Next steps

- **Radiometry with the final runs:** repeat the region-by-region radiometry check (27 Nov update, section 5.2) with these runs, to test properly whether regions with unusual NIR lose more. It runs on CPU, no GPU needed.
- **Drone transfer:** prepare the 4th-channel model for the EU drone data, with NIR brightness augmentation during training or matching the drone's NIR histogram to FLAIR's, so the model is robust to a new NIR scale.
- **Optional:** the 4th arm `rgbi_ndvi` (NIR channel *and* NDVI adapter) would complete the 2 × 2 design. Given that the adapter adds little on top of NIR as a channel, it is low priority.
- **Presentation:** update the final deck with these results.

## Glossary

- **Arm:** one model variant in the comparison (RGB, NIR channel, NDVI adapter, control).
- **Seed:** the random starting point of a training run. Different seeds show how much results vary by chance.
- **IoU / mIoU:** intersection over union of predicted and true area for one class / averaged over the 12 classes; 1 is perfect.
- **Priority classes:** water, coniferous, deciduous, brushwood, herbaceous vegetation.
- **Paired difference:** two models scored on the same test images, so image difficulty cancels out.
- **95% CI (bootstrap):** the range of the difference when the test images are re-drawn 1,000 times; * means it excludes zero; n.s. = not significant.
- **NIR:** near-infrared light (just beyond red); healthy leaves reflect it strongly.
- **NDVI:** (NIR − R) / (NIR + R), a standard vegetation index; high on healthy vegetation.
- **NGRDI:** (G − R) / (G + R), a greenness index from visible colours only; used as the no-NIR control.
- **NDVI adapter:** a small add-on (2.37 M parameters) that turns the index into a correction added inside each of SAM 3's 32 transformer blocks. It starts as "no change".
- **LoRA:** a way to fine-tune a large model by training small extra matrices instead of the original weights.
- **Region / domain:** one French department flown in one year. Test regions are never seen in training.
- **Focus:** drawing training patches with many priority-class pixels more often. Used only in the fast batch.
- **IGN:** Institut national de l'information géographique et forestière, the French mapping agency that made FLAIR-HUB.

Sources: FLAIR-HUB paper (arXiv 2506.07080) and IGN's split files (github.com/IGNF/FLAIR-HUB); IGN model cards on Hugging Face (IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet, IGNF/FLAIR-HUB_LC-A_IR_swinbase-upernet; licence etalab-2.0); VegSAM (Wu, Li & Hong, CVPRW 2026) for the NDVI adapter idea; SAM 3 (Meta, SAM License). All results: our runs on the shared GPU server, November 2026.
