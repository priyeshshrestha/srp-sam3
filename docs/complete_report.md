# Complete report: SAM 3 with near-infrared for land-cover and biodiversity mapping
Group 7 · SRP 2025/26 · Few-Shot Habitat Mapping for Biodiversity Monitoring: Adapting SAM 3 with Near-Infrared to New Aerial and Drone Imagery · state of 30 November 2026 · this document collects everything: the goals, every decision we took (including what we chose not to do, and why), all results and the plan for the EU drone data · every number comes from our own runs or measurements; nothing is estimated unless it says so

## At a glance

- **NIR helps SAM 3, by a small but very reliable amount.** Giving SAM 3 the near-infrared band raises the mIoU from 0.622 to 0.631 (+0.0095, 95% CI [+0.0082, +0.0108]). Every one of the 3 training seeds gains, and the gain appears in 15 of the 16 test regions.
- **The gain comes from the NIR information itself, not from extra model capacity.** We fed the same NDVI adapter an index computed from visible colours only. That control gains nothing (−0.0002, not significant), while the NDVI version gains +0.0080. The difference between the two, +0.0082 [+0.0069, +0.0094], is the effect of NIR.
- **Both ways of adding NIR work; the simple one is slightly better.** NIR as a 4th input channel beats the NDVI adapter by 0.0015 [0.0004, 0.0025]. It is also steadier across seeds and regions.
- **The gain is in vegetation.** Coniferous forest +0.057 IoU, deciduous +0.021, herbaceous vegetation +0.017. Buildings, roads and water hardly change.
- **SAM 3 with NIR is close to IGN's dedicated FLAIR-HUB model.** On IGN's own official test set it is 0.006 mIoU behind over all 12 classes, and slightly **ahead** on the vegetation and water classes (+0.0045). It was trained on a quarter of IGN's training data.
- **Training-free few-shot SAM is not good enough for land cover.** With one example image, SAM 2 scores below "predict the class everywhere" and SAM 3 only slightly above it (section 10). Fine-tuning is what works.
- **NDVI works as learned information, not as a hand-made mask.** A fixed NDVI rule made few-shot results worse (SAM 2: 0.266 → 0.206; SAM 3: 0.334 → 0.212), because flight campaigns record NIR on different scales (section 11).
- **The predicted maps measure habitat diversity well.** The Shannon index computed from our maps follows the true one closely (r = 0.92). NIR does not make this indicator better, because it mostly fixes confusions between vegetation types, which the index can't see (section 9).
- **On new data, a few labelled local images make the difference (section 15).** On ISPRS Potsdam (R, G, B, NIR; another country, a city, winter), the FLAIR model scores 0.68 mIoU without any local training, and NIR *hurts* there (−0.020), because leafless trees fool the NIR cue. One labelled 100 m × 100 m piece lifts it to 0.76, and 20 pieces to 0.81. From 5 pieces on, NIR helps again (+0.0074 and +0.0049, both significant).
- **Next: the EU drone data.** Public drone data with R, G, B and NIR exists, but none has land-cover labels. Section 14 gives the steps for a pilot on the mDRONES4rivers data and how to label it in our 12 classes. Section 15 shows how many labels that pilot needs: about 5 pieces of 100 m × 100 m.
- **Several first impressions from the short "fast" batch (27 Nov update) did not hold.** The NDVI adapter's large lead (+0.052), the vineyard loss and the pervious-surface collapse all disappeared in the full runs (section 12). Only the long, paired, multi-seed runs in this report are final.

## 1. The original plan and what we decided

The project proposal had two goals:

1. **Adaptation of baseline models to few-shot learning:** make segmentation foundation models (SAM 1, 2, 3) work from a handful of labelled examples.
2. **Integration of additional channels and heuristic masks:** use the NIR band, and masks based on NDVI and the Shannon diversity index, to help the model with vegetation.

Our target data, EU drone imagery, has R, G, B and NIR, but **no height**. This ruled out everything based on elevation from the start.

| Idea | What we did | Decision | Why | Section |
|---|---|---|---|---|
| Training-free few-shot (SAM 1/2/3 with 1 or 5 example images) | Benchmark on identical FLAIR episodes | **Not pursued further** | Barely above or below "predict everything"; land-cover areas are not objects | 10 |
| Fine-tuning SAM 3 (LoRA + its segmentation head) | 12,000-step runs, 3 seeds | **Main method** | 0.62–0.63 mIoU, close to IGN's specialist | 3–8 |
| NIR as a 4th input channel | Paired against RGB | **Adopted (recommended)** | +0.0095, every seed, 15 of 16 regions | 4 |
| NIR as NDVI through an adapter (VegSAM-style) | Paired, with a no-NIR control | Works, **not preferred** | +0.0080; slightly below the channel and less steady | 4 |
| Visible-index control (same adapter, no NIR) | Paired against RGB | Control only | Shows the gain is NIR, not adapter capacity | 4 |
| NDVI as a hand-made mask | Tested on SAM 2 and SAM 3 few-shot | **Dropped** | Made results worse; NDVI scales differ between campaigns | 11 |
| Shannon diversity as an input mask | Not trained | **Dropped** | Computed from R and NIR, which the model already sees; the control showed that a hand-made index without new information adds nothing; would cost ~1.5 GPU-days | 9 |
| Shannon diversity as an output (biodiversity indicator) | Computed from all models' maps | **Adopted** | Cheap and meaningful: r = 0.92 with the truth | 9 |
| Height (DSM) and height-based Shannon | Not used | **Ruled out** | The drone data has no height | 1 |
| LPIS crop labels (FLAIR-HUB) | Checked | **Not used** | Crop types, 77% background, need time series (24.4% mIoU even for IGN) | 27 Nov update |
| Training-data focus on priority classes | Used in the fast batch | **Dropped** | Made pervious surface collapse; final runs train without it | 12 |
| IGN's published FLAIR-HUB models | Run on our test set | **Reference** | Tells us how good "good" is on this data | 8 |
| Test outside FLAIR before drone labels exist | ISPRS Potsdam (R, G, B, NIR, full labels): zero-shot, then few-shot fine-tuning with 1, 5, 20 labelled pieces | **Done** | Closest public labelled data; answers "how many labels do we need?" | 15 |

## 2. The question and the setup

**The question.** Does SAM 3, a large pretrained segmentation model, map land cover and vegetation better when it also gets the near-infrared (NIR) band? Our target data, EU drone imagery, has R, G, B and NIR, but no height. NIR matters because healthy plants reflect it strongly, so it separates vegetation types that look alike in colour.

**The data: FLAIR-HUB.** Aerial images of France at 20 cm per pixel, with four bands (R, G, B, NIR) and a land-cover label for every pixel. We evaluate the 12 land-cover classes listed in section 6.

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
- no training-data focus: every training patch is equally likely (the fast batch used a focus, see section 12).

**How we score.**

- **IoU** of a class: the overlap between the predicted and the true area of that class, divided by their union. 1 is perfect, 0 is no overlap.
- **mIoU:** the average IoU over the 12 classes. The pixels are pooled over all 50,700 test images first, so large and small images count by their pixels.
- **Priority classes:** water, coniferous, deciduous, brushwood and herbaceous vegetation, the classes most relevant to biodiversity.
- **Δ (difference):** always *paired*. Both models are scored on the same test images, so image difficulty cancels out.
- **95% CI (confidence interval):** we re-draw the 50,700 test images 1,000 times at random (bootstrap) and take the middle 95% of the differences. If the interval excludes 0 (marked *), the difference is not explained by which test images happened to be in the test set. It does **not** cover training randomness; that is what the 3 seeds are for.

## 3. Main result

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

## 4. The four questions, answered with paired comparisons

![Figure 2. Paired differences in mIoU with 95% confidence intervals (3 seeds pooled, 50,700 test images). Blue: the interval excludes zero. Grey: not significant.](docs/fig/final_deltas.png){full}

| Question | Comparison | Δ mIoU | 95% CI | per seed (0, 1, 2) |
|---|---|---|---|---|
| 1. Does NIR help? | NIR channel − RGB | **+0.0095** * | [+0.0082, +0.0108] | +0.0066, +0.0078, +0.0140 |
| 2. Does NIR through the NDVI adapter help? | NDVI adapter − RGB | **+0.0080** * | [+0.0067, +0.0093] | +0.0077, +0.0062, +0.0101 |
| 3a. Does the adapter help without NIR? | control − RGB | −0.0002 | [−0.0010, +0.0006] | −0.0007, −0.0012, +0.0013 |
| 3b. Is the adapter's gain due to NIR? | NDVI adapter − control | **+0.0082** * | [+0.0069, +0.0094] | +0.0084, +0.0074, +0.0088 |
| 4. Which NIR route is better? | NDVI adapter − NIR channel | **−0.0015** * | [−0.0025, −0.0004] | +0.0011, −0.0016, −0.0039 |

(The per-seed values are differences of the per-seed mIoUs; the pooled Δ is computed from the combined pixel counts, so it is not exactly their average.)

**1. NIR helps.** +0.0095 mIoU, positive in all three seeds, with an interval far from zero. In relative terms this is about 1.5% better mIoU. It is small because most classes (buildings, roads, water) are already easy from colour alone; the gain is concentrated in vegetation (section 6).

**2. The NDVI adapter helps too,** +0.0080, again positive in every seed.

**3. The gain comes from NIR, not from the adapter.** This is the key result of the control arm.

- The control adapter, which sees no NIR, changes nothing: −0.0002, with an interval centred on zero. Its seeds scatter around zero (−0.0007, −0.0012, +0.0013).
- The NDVI adapter beats the control by +0.0082 in every seed (+0.0084, +0.0074, +0.0088).
- The two adapters are identical except for the index they compute. So the adapter's 2.37 million extra parameters do not, by themselves, make SAM 3 better. **The information in the NIR band does.**

**4. NIR as a 4th channel is slightly better than NIR through the NDVI adapter.** The difference is small (0.0015) and not the same in every seed (seed 0 favours the adapter). But the channel route also:

- varies less between seeds (sd 0.0003 against 0.0017);
- helps in more regions (15 of 16 against 12 of 16, section 7);
- helps more classes (bare soil, agricultural land and herbaceous vegetation gain more, section 6);
- is simpler: one widened input layer instead of an adapter in 32 blocks.

A likely reason: NDVI compresses NIR and red into one number per pixel. The 4th channel gives the model the raw NIR value and lets it learn its own combinations with all three colours.

## 5. How the training went: loss curves

Every run records its training loss (the error on the training images it is learning from) every 20 steps. Each value below is smoothed over 500 steps.

![Figure 3. Training loss of the four arms (mean of 3 seeds; the band spans the lowest to the highest seed) and the learning-rate schedule (warm-up over 200 steps, then a cosine decay to zero).](docs/fig/loss_curves.png){full}

![Figure 4. Training-loss difference to the RGB model, per seed and then averaged. All arms of one seed see the same images in the same order, so this is a paired comparison; below zero = lower loss than RGB.](docs/fig/loss_diff.png){full}

| Arm | loss, first 100 steps | loss, last 1,000 steps (mean of seeds) | per seed |
|---|---|---|---|
| RGB | 1.122 | 0.3716 | 0.3718, 0.3678, 0.3750 |
| RGB + NIR channel | 1.118 | 0.3642 | 0.3664, 0.3598, 0.3663 |
| RGB + NDVI adapter | 1.113 | 0.3587 | 0.3599, 0.3538, 0.3623 |
| RGB + visible-index control | 1.116 | 0.3717 | 0.3745, 0.3669, 0.3737 |

**Takeaways.**

1. **All 12 runs trained cleanly.** The loss falls steeply in the first ~500 steps (1.15 to about 0.6), then slowly to about 0.37. There are no spikes, no divergence and no jumps where runs were paused and resumed.
2. **Training was not fully finished.** The curves still slope downwards when the learning rate reaches zero. Longer training would probably still help a little: going from 4,000 to 12,000 steps raised the RGB model from 0.606 to 0.622 mIoU.
3. **The paired difference shows the same picture as the test results** (Figure 4):
   - the NIR channel runs about 0.01 below RGB from step ~1,500 onwards;
   - the NDVI adapter needs time: it starts as "no change" and only reaches the same level after step ~6,000;
   - the visible-index control stays around zero for the whole run.
4. **The NDVI adapter fits the training images best but is not best on the test set.** It ends with the lowest training loss (0.359 against 0.364 for the NIR channel), yet scores slightly lower on the held-out test regions. With 2.4 M more trainable parameters, it fits the training data a little more closely and generalises a little less. This is a hint, not a proof: we did not track a separate validation loss during training.
5. **The wiggles are shared by all arms.** Since every arm sees the same images at the same step, a hard batch raises all four curves at once. The curves themselves are therefore noisier than the differences between them.

## 6. Where does NIR help? Results per class

![Figure 5. Change in IoU per class against the RGB model, with 95% confidence intervals (3 seeds pooled). Blue: NIR as 4th channel. Orange: NDVI adapter. Green: the visible-index control without NIR.](docs/fig/final_per_class.png){full}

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
- **The hard classes stay hard.** Brushwood (0.32) and plowed land (0.34) are low for every model, including IGN's (section 8). Their boundaries are fuzzy even for human annotators.

## 7. Results per test region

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
- **D085_2019 is the only region where both NIR routes lose** (−0.015 and −0.019). In our radiometry check (27 Nov update, section 5.2), D085_2019 had the brightest NIR of all regions: its roads have a NIR/red ratio of 1.02, the highest we measured (the lowest region is at 0.36). A region whose NIR is recorded on an unusual scale is exactly where a model that learned to rely on NIR could be misled. This is one region, so it is a hypothesis, not a proof, but it is the most relevant warning for the drone transfer (section 14).

This table describes the results; with 16 regions and 4 comparisons it is not corrected for multiple testing.

**Do regions with unusual NIR lose more? Not in general (radiometry check, 30 Nov).** We tested the D085_2019 idea on all 16 test regions with the final runs (mean of the 3 seeds per arm). Before looking, we fixed three measures of how unusual a region's colours are compared with the training regions:

- the colour distance over R, G, B and NIR (as in the 27 Nov update);
- the same distance on NIR only;
- how far the roads' NIR/red ratio is from the training regions' average (0.63).

| Gain per region, related to … | colour distance (all bands) | NIR-only distance | road NIR/red ratio |
|---|---|---|---|
| RGB + NIR − RGB | r = −0.20 (p 0.48) | r = −0.58 (p 0.057) | r = −0.37 (p 0.14) |
| NDVI adapter − RGB | r = −0.14 (p 0.61) | r = −0.47 (p 0.063) | r = −0.33 (p 0.22) |
| NDVI adapter − control | r = −0.16 (p 0.55) | r = −0.54 (p 0.054) | r = −0.36 (p 0.16) |

(Pearson r over 16 regions; p from 10,000 random reshufflings.)

- **The negative correlations come from one region.** D085_2019's NIR distance is 2.76; all other regions are at 1.04 or below. The rank correlation (Spearman), which a single extreme point can't dominate, is close to zero (−0.03 to +0.31, none significant).
- **Without D085_2019, the sign flips.** Across the other 15 regions, a more unusual NIR goes with a slightly *larger* NIR gain (Pearson r = +0.21 to +0.49). Only 1 of these 18 checks reaches p < 0.05 (Spearman, RGB + NIR − RGB against the road ratio: +0.59, p 0.03), which is about what chance gives. We did this check after seeing the result, so it only describes the data.
- **What this means.** The FLAIR data don't show that a moderately different NIR scale costs the model anything. Only the one extreme region lost, so the risk is real for very unusual NIR, not for every new campaign. For the drone data, this is one more reason to check how far its NIR is from FLAIR's before trusting zero-shot maps.

## 8. Comparison with IGN's own FLAIR-HUB models

**Why.** So far SAM 3 could only be compared with itself. IGN, the French mapping agency that made FLAIR-HUB, publishes trained segmentation models. Running them on our test images shows how good fine-tuned SAM 3 is compared with a specialist built for exactly this data, and whether NIR helps the specialist too.

**The models.** Swin-Base encoder with an UPerNet decoder (89.4 million parameters), trained fully supervised by IGN on all 152,225 official training patches, four times our 37,900. They are the "aerial imagery only" baselines of the FLAIR-HUB paper. Licence: etalab-2.0 (attribution to IGN).

- **IGN RGB** reads R, G, B.
- **IGN NIR-R-G** reads NIR, R, G: **NIR replaces blue**. It is not RGB+NIR, but it gives IGN's own "with NIR vs without NIR" comparison.

**How we made it fair.**

- **Same images:** all 50,700 test images, IGN's official test set. None of the test regions is in IGN's training data (checked against IGN's split files), so IGN's models had no unfair advantage.
- **Same classes:** IGN's models choose among 15 classes. We let them choose only among our 12. Their unrestricted choice would have been different on only 0.05% (RGB) and 0.08% (NIR-R-G) of the pixels.
- **Correctly loaded:** our loader takes every weight from IGN's file and refuses any mismatch. On the same inputs, our version gives exactly the same output as IGN's own code (maximum difference 0.0).
- **Same scoring code** as for our runs.
- Our arms here are **seed 0** (the comparison script takes one run per model). Seed 0 is close to its 3-seed mean in every arm (section 3).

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

## 9. Biodiversity indicator: Shannon diversity from the predicted maps

**What the Shannon index is.** H = −Σ pᵢ · ln pᵢ, where pᵢ is the share of class i in an area. A patch with one class has H = 0; the more classes, and the more evenly they share the area, the higher H (at most ln 12 = 2.48 for all 12 classes in equal parts). In ecology it is a standard measure of habitat diversity.

**How Shannon came into the project, and why it is not about height.** The original idea was a *local* Shannon map: in every 7 × 7 pixel window, how varied are the values of one band? On a height model this measures vegetation structure (canopy layers); on NDVI it measures how patchy the vegetation is. Height is not available for the drone data, so only the NDVI version could ever transfer.

**Decision 1: no Shannon input mask.** A Shannon map of NDVI is computed from R and NIR, which the NIR-channel model already sees in full. Our control experiment showed that a hand-made index carrying no new information (NGRDI) adds nothing, so we expect about zero gain from this one too. Testing it properly would cost about 1.5 GPU-days (3 seeds × 12,000 steps). We decided against it.

**Decision 2: Shannon as an output.** This is how ecologists use the index, and it turns our segmentation model into a biodiversity indicator. For each test patch, we compute H from the predicted map and from the true labels, and compare. It needs no GPU: the per-image results we saved already contain the predicted and true pixel counts of every class.

| Model | seeds | mean H, true | mean H, predicted | bias | mean error per patch | Pearson r | error per region |
|---|---|---|---|---|---|---|---|
| SAM 3, RGB | 3 | 0.858 | 0.903 | +0.045 | 0.1406 ± 0.0012 | 0.915 | 0.028 |
| SAM 3, RGB + NIR channel | 3 | 0.858 | 0.914 | +0.056 | 0.1401 ± 0.0015 | 0.918 | 0.027 |
| SAM 3, RGB + NDVI adapter | 3 | 0.858 | 0.912 | +0.054 | 0.1391 ± 0.0005 | 0.918 | 0.028 |
| SAM 3, visible-index control | 3 | 0.858 | 0.902 | +0.044 | 0.1396 ± 0.0007 | 0.916 | 0.027 |
| IGN, RGB | 1 | 0.858 | 0.856 | −0.002 | 0.1374 | 0.912 | 0.031 |
| IGN, NIR-R-G | 1 | 0.858 | 0.870 | +0.012 | 0.1335 | 0.916 | 0.032 |

50,410 test patches (those with at least 1,000 labelled pixels). "Error per region" uses the class shares of each test region as a whole.

| Paired difference in mean error per patch (negative = closer to the truth) | Δ | 95% CI |
|---|---|---|
| NIR channel − RGB | −0.0004 | [−0.0012, +0.0003] |
| NDVI adapter − RGB | −0.0014 * | [−0.0022, −0.0007] |
| visible-index control − RGB | −0.0010 * | [−0.0014, −0.0006] |
| IGN RGB − SAM 3 RGB | −0.0032 * | [−0.0044, −0.0019] |
| IGN NIR-R-G − SAM 3 RGB | −0.0071 * | [−0.0084, −0.0058] |

**What it means.**

1. **The maps are a good diversity indicator.** Predicted and true H correlate at r = 0.92 for every model. Per patch the error is about 0.14 (on a mean of 0.86); per region it is only about 0.03, because errors in single patches cancel out over a region.
2. **SAM 3 slightly overestimates diversity** (+0.045 to +0.056): its maps contain small extra patches of other classes. IGN's models are almost unbiased.
3. **NIR does not make the indicator better.** The NIR channel's improvement is not significant (−0.0004). The NDVI adapter's small improvement (−0.0014) is matched by the control without NIR (−0.0010), so it comes from the adapter, not from NIR.
4. **Why NIR helps the map but not the index.** NIR mainly fixes confusions *between* vegetation types, for example coniferous called deciduous. That changes which class is predicted, but hardly how many classes there are or how evenly they share the patch, which is all the Shannon index sees. **A correct diversity number does not mean a correct map**; for biodiversity work, both should be reported.
5. **IGN's specialist is the best diversity estimator**, mainly because it doesn't add spurious small patches.

## 10. Few-shot without training: SAM 1, 2 and 3 with example images

**The setup.** This is the project's first goal in its purest form: the model is **not trained** at all and gets only 1 or 5 labelled example images (the "support") of a class, then must find that class in a new image (the "query").

- **Episodes:** 300 (12 classes × 25), identical for every model. Support and query come from different regions. Each class must cover 2–90% of both images.
- **SAM 1 and SAM 2:** PerSAM-style prompting (a feature prototype from the support mask, matched against the query to place point prompts).
- **SAM 3:** the FSS-SAM3 recipe (support and query placed side by side on one canvas, one example box).
- **Data:** the FLAIR-HUB toy subset (250 patches, 10 regions), RGB, run on a laptop GPU. These numbers are **preliminary**.
- **Baseline:** "predict everything" (all_fg) marks the whole query image as the class. A class that fills most of the image scores well this way, so any method must beat it to be useful.
- Fairness note: each model is compared with its own best available few-shot recipe, not with an identical method.

| Model and setting | mIoU | "predict everything" | images with an empty prediction |
|---|---|---|---|
| SAM 2, 1 example | 0.266 | 0.293 | 0% |
| SAM 2, 5 examples | 0.345 | 0.301 | 0% |
| SAM 2, prompt from the query's own truth (upper bound, not a method) | 0.601 | 0.293 | 0% |
| SAM 3, 1 example | 0.334 | 0.293 | 34% |
| *For comparison:* SAM 3 fine-tuned on FLAIR (sections 3–4) | 0.62–0.63 | | |

The SAM 3 5-example run covered only 79 of 120 episodes and is not reported. SAM 1 was not run (its weights could not be downloaded on the laptop).

**What it means.**

- **SAM 2 with one example is worse than marking everything**, and five examples only help a little.
- **SAM 3 is slightly better than "everything", but returns nothing at all on a third of the images.** It looks for object instances, and land-cover classes like grassland or forest are areas, not objects.
- **Even a perfect prompt (the upper bound, 0.601) stays below the fine-tuned model.**
- **Decision:** we moved from training-free few-shot to fine-tuning. "Few-shot" for the drone data now means *few-shot fine-tuning*: start from our FLAIR-trained model and adapt it with a handful of labelled drone images (section 14). Section 15 tests exactly this on ISPRS Potsdam.

## 11. NDVI as a hand-made mask, and how campaigns record NIR

**The test.** On the few-shot benchmark (section 10, 175 vegetation episodes), we used the NIR band *after* segmentation, without any training:

- **NDVI read-out:** the mean NDVI inside the predicted region against inside the true region.
- **Local Shannon of NDVI read-out:** the patchiness of NDVI (7 × 7 pixel windows) inside the predicted against the true region. This is the original Shannon idea, computed on NDVI instead of height.
- **NDVI gate (the heuristic mask):** keep only predicted pixels whose NDVI lies within the range found under the support example's mask (2nd to 98th percentile). The range comes from the support alone, so nothing is tuned on the images being scored.

| | SAM 2, 1 example | SAM 3, 1 example |
|---|---|---|
| NDVI of predicted vs true region: r (mean error) | 0.73 (0.08) | 0.86 (0.06) |
| Local Shannon of NDVI, predicted vs true region: r | 0.68 | 0.80 |
| mIoU without the gate | 0.266 | 0.334 |
| **mIoU with the NDVI gate** | **0.206** | **0.212** |

- **As read-outs, NDVI and its local Shannon work:** measured inside the predicted regions, they follow the true values (r = 0.68–0.86).
- **As a mask, NDVI makes both models clearly worse**, on vegetation and on the other classes alike.

**Why it fails: campaigns record NIR on different scales.** FLAIR-HUB images are 8-bit values, scaled per flight campaign, not calibrated reflectance. Our radiometry check (all 37 regions, up to 30 patches each) compared how much the same class differs *between* regions with how much it differs *within* one region:

| between-region / within-region spread | R | G | B | NIR |
|---|---|---|---|---|
| roads (impervious surface) | 0.6 | 0.6 | 0.6 | **1.0** |
| coniferous | 0.7 | 0.7 | 0.7 | **1.6** |
| deciduous | 0.6 | 0.6 | 0.6 | 0.9 |
| herbaceous vegetation | 0.5 | 0.5 | 0.5 | 0.8 |

- **The colour bands are consistent across campaigns** (ratios well below 1).
- **NIR is not.** On roads, which don't change with the season, the NIR/red ratio varies about 3× between regions (0.36 to 1.02).
- So the same plant has a different NDVI in different regions, and an NDVI range taken from one region does not fit another.

**Decision.** NIR enters the model as a learned input (the 4th channel), and no fixed NDVI rules are used. Two things were **not** tested: an NDVI mask applied after the fine-tuned model, and the NDVI adapter on top of the NIR channel. One reservation for later: drone cameras such as MicaSense or the DJI Mavic 3M measure *calibrated reflectance*, where NDVI values are more stable. A simple NDVI mask deserves one re-check once labelled drone data exists.

## 12. What changed since the 27 November update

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

## 13. What the predictions look like

The report program picks example images **by fixed rules**, never by hand: among the 28,210 test images that contain at least 3 classes covering at least 5% each, it takes the images where NIR helped most, hurt most, where both models are good, and where both fail (seed 0). These are deliberately extreme cases, not typical ones. Two of them:

![Figure 6. Where NIR helped most (region D076_2019). The lower field is labelled agricultural land. In the colour image it looks like bare soil, and the RGB model calls it plowed land (khaki, mIoU 0.364). The NIR-channel model labels it correctly (0.903). The NDVI adapter is in between (0.671); the visible-index control, without NIR, makes the RGB model's mistake (0.467).](docs/fig/final_example_nir_helped.png){full}

![Figure 7. Where NIR "hurt" most (region D071_2020). The RGB model labels the large field correctly as plowed land (0.931); the NIR-channel model calls it agricultural land (0.323). But the visible-index control, which never sees NIR, makes exactly the same mistake (0.321). So this is run-to-run variation between two similar-looking classes, not damage done by NIR.](docs/fig/final_example_variation.png){full}

Figure 7 shows why the control arm is useful beyond the headline: without it, this image would look like evidence that NIR can mislead the model.

The images come from FLAIR-HUB (IGN, licence etalab-2.0).

## 14. Towards the EU drone data

**What we need from a test dataset.** R, G, B and NIR (no height needed); a resolution we can bring close to FLAIR's 20 cm; landscapes that contain our classes; and, for any measured result, **pixel labels**.

**Candidates we checked** (public records, checked on 29 November 2026):

| | mDRONES4rivers (Zenodo 5828865) | ICAERUS drone datasets (EU project) |
|---|---|---|
| What | River island Nonnenwerth, Rhine, Germany; about 8 ha | About 80 datasets: vineyards (Canyelles, Spain), olive groves, forests (Lithuania), livestock, rural logistics |
| Camera | MicaSense multispectral: B, G, R, red-edge, NIR; plus an RGB camera and a surface model | Mostly DJI Mavic 3M: RGB camera plus G, R, red-edge, NIR; hyperspectral and thermal sets |
| Resolution | 25 cm (close to FLAIR) | A few cm (must be downsampled) |
| Dates | Seasons from spring 2019 to autumn 2020 | 2023–2025, many flights |
| Labels | **None** | **No land-cover masks** (detection boxes for plants or animals; vine-row outlines in one set) |
| Licence | CC BY 4.0 | per record |

**Assessment.**

- **Spectrally, both fit**: R, G, B and NIR, without height.
- **mDRONES4rivers is the closest in resolution and landscape:** 25 cm, with river, trees, meadows and gravel banks that map onto our classes. But it is small (by our estimate 6–8 FLAIR-sized tiles per flight date) and unlabelled.
- **ICAERUS vineyards** need strong downsampling and contain mostly one scene type.
- **Which one resembles the final test data depends on what that data is.** We still need its name or link. If it comes from ICAERUS, we should pilot on ICAERUS instead; the steps are the same.
- **Without labels, no few-shot number can be measured.** Few-shot adaptation needs a few labelled images to learn from and labelled images to score on, so we have to label a small set ourselves.

**Pilot on mDRONES4rivers: the steps.**

1. **Download** one or two seasonal archives and the metadata table (1.5 GB in total; cite the authors, CC BY 4.0).
2. **Inspect the files:** band order (the record says B, G, R, red-edge, NIR, flag; we verify it on the pixels, as we did for FLAIR), value type and scale (reflectance), no-data areas, coordinate system.
3. **Convert to our model's input:**
   - take R, G, B and NIR all from the MicaSense image, so the four bands are aligned (the separate RGB camera is not mixed in);
   - resample from 25 cm to 20 cm;
   - bring the values to FLAIR's 8-bit range. We compare two ways: a per-band percentile stretch, and matching each band's mean and spread to FLAIR's;
   - red-edge and the surface model are not used.
4. **Cut into 512 × 512 tiles** like FLAIR; everything outside the island is "unlabelled".
5. **Zero-shot run (no labels needed):** our best model (RGB + NIR channel, seed 0) and the RGB model predict every tile; we look at the maps and compare the drone NIR and NDVI values with FLAIR's.
6. **Label** two or three flight dates completely (about 15–20 tiles), in our 12 classes (table below).
7. **Few-shot fine-tuning:** start from the trained model and train briefly on k = 1, 3 and 5 labelled tiles of one date; score on the other dates. Repeat with different tiles, and compare RGB against RGB + NIR.
8. **Score** with mIoU over the classes present, the "predict everything" baseline and the Shannon index per tile.

New code is needed for steps 3, 7 and 8 (conversion, short fine-tuning from a checkpoint, scoring on drone tiles); GPU use is small. The labelling is the main effort.

**How to label: the 12 classes.** One label image per tile: a single-band 8-bit GeoTIFF on exactly the same 20 cm grid as the tile. Each pixel holds the FLAIR class number below; **0 = unlabelled** (left out of training and scoring). Practical tools: QGIS (draw polygons with a class number on the image, then "Rasterize" onto the tile grid) or CVAT (with AI-assisted outlines, exported as masks). For borderline cases, follow IGN's class definitions in the FLAIR documentation, so our labels mean the same as the training labels.

| Value | Class | Practical meaning | Expected on the island? |
|---|---|---|---|
| 1 | building | roofs of any building | yes (to be checked on the images) |
| 2 | pervious surface | unsealed artificial ground: gravel paths, sports grounds, gardens | likely |
| 3 | impervious surface | sealed surfaces: asphalt, concrete, paving | likely (paths, landing) |
| 4 | bare soil | natural bare ground: sand, gravel banks, earth | likely (river banks) |
| 5 | water | river, ponds | yes |
| 6 | coniferous | needle-leaved trees | possibly a few |
| 7 | deciduous | broad-leaved trees | yes (riverside forest) |
| 8 | brushwood | shrubs, low woody vegetation | likely |
| 9 | vineyard | vine rows | probably not |
| 10 | herbaceous vegetation | grassland, meadows, lawns | yes |
| 11 | agricultural land | crop fields | probably not |
| 12 | plowed land | freshly worked bare fields | probably not |
| 0 | unlabelled | anything unclear, shadows you can't classify, outside the island | |

What the island contains is still to be checked on the images; the last column is our expectation, not a fact.

## 15. A first test outside FLAIR: ISPRS Potsdam, zero-shot and few-shot

**Why this test.** Until labelled drone data exists, we can't measure anything on drone images (section 14). So we took the public dataset that is closest to the EU drone data **and has full labels**: the ISPRS Potsdam benchmark. It lets us answer the two practical questions now:

1. How well does our FLAIR-trained model work on new data **as it is** (zero-shot)?
2. How much do **a few labelled local images** improve it (few-shot fine-tuning), and does NIR help there?

**The data.**

- 38 image tiles over Potsdam, Germany, each 6000 × 6000 pixels at **5 cm** (much finer than FLAIR's 20 cm, like a drone).
- Bands **R, G, B and NIR**; no height used. Every pixel labelled.
- **The official benchmark split:** 24 tiles for training, 14 for testing. We score **only on the 14 test tiles**; few-shot examples come only from the 24 training tiles.
- Potsdam is an aerial survey, not a drone flight. But it differs from FLAIR in nearly every way that matters for transfer: another country, another camera, a city instead of mostly countryside, and **winter**.

**How we prepared it.** All rules below were fixed before we saw any result.

- **Resolution:** resampled from 5 cm to FLAIR's 20 cm. Images take the mean of 4 × 4 pixels; labels take the most common class. This gives 1500 × 1500 pixels per tile, cut into 9 pieces of 500 × 500 pixels (100 m × 100 m). That makes 126 test pieces.
- **Checks:**
  - the 4th band is NIR: on every one of the 38 tiles, trees have a higher NDVI than roads, by 0.17 to 0.27;
  - every label colour is known. One label file stores slightly noisy colours, which we map to the nearest legend colour.
- **Classes.** Potsdam scores 4 classes: impervious surfaces, building, low vegetation and tree. Car and clutter are left out of scoring, as is common for this benchmark. Our model predicts 12 FLAIR classes, which we merge into Potsdam's 4:

| Potsdam class | our FLAIR classes counted as it |
|---|---|
| impervious surfaces | impervious surface |
| building | building |
| low vegetation | pervious surface, vineyard, herbaceous vegetation, agricultural land |
| tree | coniferous, deciduous, brushwood |
| (always wrong) | bare soil, water, plowed land |

**Zero-shot: the FLAIR models as they are** (seed 0, 14 test tiles, 20 cm).

| Model | mIoU | impervious | building | low vegetation | tree | tree pixels called low vegetation |
|---|---|---|---|---|---|---|
| SAM 3, RGB | **0.682** | 0.764 | 0.923 | 0.596 | 0.446 | 40% |
| SAM 3, RGB + NIR channel | 0.662 | 0.762 | 0.905 | 0.579 | 0.403 | 45% |
| Paired RGB + NIR − RGB | **−0.020** * [−0.026, −0.014] | | | | | |

The confidence interval resamples whole test tiles, because the pieces of one tile are not independent. At 10 cm the picture is the same: RGB 0.692, RGB + NIR 0.668.

- **Buildings and roads transfer well** (0.92 and 0.76) without any Potsdam training.
- **Trees are the weak point.** About 40% of all tree pixels are called low vegetation.
- **Here NIR hurts.** The NIR model is 0.020 worse, and most of the loss is in trees (−0.043); buildings and low vegetation lose −0.018 and −0.017.
- **Why: Potsdam was flown in winter.** The trees have no leaves, so on Potsdam trees and low vegetation have the same NDVI (0.178 and 0.182 on the test tiles). Our FLAIR images were all flown between May and mid-October (season check). The model learned there that "bright in NIR" means leaves, and in a leafless city that cue points the wrong way. This is the risk we flagged for the drone data (conclusion 7, section 16): **NIR that is recorded differently from training can mislead the model.**

**Does rescaling the bands fix it? No.** If the problem were only *how bright* Potsdam's camera records each band, rescaling the bands to FLAIR's brightness should help. Such a rescaling needs no labels, so it would be the cheapest fix for the drone data.

- **How we rescaled.** For each band, we took the mean and spread of the images of the 24 Potsdam *training* tiles, and the same of 1,000 fixed random FLAIR training patches. Then we linearly shifted and stretched every Potsdam band to FLAIR's values. We fixed this rule before looking at any result.
- **How different the bands are.** Potsdam is darker and less contrasted in R, G and B (mean about 86–92 against 101–111 in FLAIR). Its NIR is close to FLAIR's (mean 97 against 107).

| Zero-shot, 14 test tiles | mIoU | tree | Δ vs the same model, not rescaled |
|---|---|---|---|
| RGB, all bands rescaled | 0.681 | 0.449 | −0.0015 [−0.0043, +0.0011] |
| RGB + NIR, only NIR rescaled | 0.663 | 0.414 | +0.0012 [−0.0008, +0.0031] |
| RGB + NIR, all bands rescaled | 0.660 | 0.393 | −0.0022 * [−0.0037, −0.0007] |

Rescaling changes nothing that matters, and the NIR model stays about 0.02 behind RGB. **The problem is not the camera's scale but the season:** leafless trees really do look like grass in NIR, and no rescaling can change that. Only local examples fix it (below). For the drone data, this means a simple rescaling is not a substitute for a few labels. It would still be worth checking once when a camera records NIR on a very different scale, which Potsdam's camera doesn't.

**Few-shot fine-tuning: the setup.**

- **Start model:** our FLAIR-trained model (seed 0), RGB or RGB + NIR.
- **Training:** a short fine-tune on **k labelled pieces** from Potsdam's training tiles, with k = 1, 5 and 20.
  - We train the same parts as in the FLAIR training (section 2), for 300 steps of 8 images, with random 90° rotations and flips.
  - Potsdam labels become FLAIR classes for training: tree → deciduous, low vegetation → herbaceous vegetation; impervious surfaces and building map to the FLAIR classes of the same name.
- **Which pieces:** drawn at random from the 214 training pieces that are at least half labelled.
  - The 5 pieces include the 1 piece, and the 20 include the 5.
  - We repeat everything **3 times with different pieces** ("repetitions"), because with one labelled piece the result depends on which piece it is.
  - **RGB and RGB + NIR always get exactly the same pieces**, so their difference is paired.
- **Third start model, plain SAM 3 with NIR,** without any FLAIR training, with the same recipe at k = 1, 5 and 20. It tells us whether the FLAIR training is still worth anything once local labels exist.
- **Fixed in advance:** the 300 steps and all other settings were set before any result and not tuned on the test tiles.

**Few-shot results** (14 test tiles; mean ± sd over the 3 repetitions).

![Figure 8. ISPRS Potsdam, 14 official test tiles. (a) mIoU against the number of labelled 100 m × 100 m pieces used for fine-tuning; k = 0 is the FLAIR model without any Potsdam training. Open circles: the single repetitions (different labelled pieces); line: their mean. (b) Tree IoU, the class that changes most (mean of the repetitions).](docs/fig/potsdam_fewshot.png){full}

| Start model | k = 0 (zero-shot) | k = 1 | k = 5 | k = 20 |
|---|---|---|---|---|
| FLAIR-trained, RGB | 0.682 | 0.764 ± 0.014 | 0.786 ± 0.006 | 0.806 ± 0.002 |
| FLAIR-trained, RGB + NIR | 0.662 | 0.764 ± 0.015 | **0.794** ± 0.005 | 0.811 ± 0.003 |
| Plain SAM 3, RGB + NIR (no FLAIR training) | – | 0.741 ± 0.031 | 0.790 ± 0.003 | **0.812** ± 0.003 |

| Paired difference (same pieces, 3 repetitions pooled) | k = 1 | k = 5 | k = 20 |
|---|---|---|---|
| RGB + NIR − RGB (both FLAIR-trained) | +0.0005 [−0.0065, +0.0080] | **+0.0074** * [+0.0050, +0.0097] | **+0.0049** * [+0.0011, +0.0092] |
| Plain SAM 3 − FLAIR-trained (both RGB + NIR) | **−0.0230** * [−0.0373, −0.0123] | −0.0035 [−0.0091, +0.0021] | +0.0012 [−0.0031, +0.0051] |

| IoU per class (mean of 3 repetitions) | impervious | building | low vegetation | tree | tree pixels called low vegetation |
|---|---|---|---|---|---|
| FLAIR RGB, zero-shot | 0.764 | 0.923 | 0.596 | 0.446 | 40% |
| FLAIR RGB, k = 1 | 0.824 | 0.906 | 0.685 | 0.639 | 16% |
| FLAIR RGB, k = 20 | 0.859 | 0.925 | 0.739 | 0.700 | 15% |
| FLAIR RGB + NIR, zero-shot | 0.762 | 0.905 | 0.579 | 0.403 | 45% |
| FLAIR RGB + NIR, k = 1 | 0.826 | 0.906 | 0.692 | 0.633 | 18% |
| FLAIR RGB + NIR, k = 20 | 0.865 | 0.930 | 0.741 | 0.706 | 15% |
| Plain SAM 3 RGB + NIR, k = 1 | 0.800 | 0.878 | 0.660 | 0.628 | 20% |
| Plain SAM 3 RGB + NIR, k = 20 | 0.864 | 0.930 | 0.743 | 0.711 | 15% |

**What it means.**

1. **A single labelled piece already helps a lot.** One labelled 100 m × 100 m piece raises the mIoU from 0.68 to 0.76. Most of that gain is trees (0.45 → 0.64): the model quickly learns what leafless trees look like here. With 20 pieces it reaches 0.81. Which piece is labelled matters at k = 1: the three repetitions range from 0.748 to 0.776. By k = 20 they differ by at most 0.006.
2. **NIR turns from a handicap into a gain after a few local examples.** Zero-shot, NIR costs 0.020. With 1 labelled piece, both models are level. With 5 and 20 pieces, the NIR model is ahead by +0.0074 and +0.0049, both with intervals above zero. Once the model has seen local NIR values, it can use them again, and the gain is about as large as on FLAIR (+0.0095, section 4).
3. **FLAIR training matters when local labels are very few.**
   - With 1 labelled piece, plain SAM 3 is clearly behind our FLAIR-trained model: −0.0230, interval below zero. It also depends more on which piece is labelled: its three repetitions range from 0.706 to 0.762, against 0.748 to 0.773 for the FLAIR-trained RGB + NIR model on the same pieces.
   - With 5 or 20 labelled pieces, plain SAM 3 does as well as our FLAIR-trained model (−0.0035 and +0.0012, both not significant).
   - So FLAIR training buys a model that works **without** local labels (plain SAM 3 untrained scored 0.18 mIoU on FLAIR, technical report, section 5.1) and a better, steadier start from very few labels. Its advantage is gone by 5 pieces.
4. **For the EU drone data this gives a clear recipe:**
   - start from the FLAIR-trained **RGB + NIR** model;
   - label **at least about 5** pieces of 100 m × 100 m from the drone data;
   - fine-tune briefly, about 40 minutes on one GPU.
   
   Without local labels, use the RGB model, or treat the NIR model's maps with care if the flight season or camera differs from FLAIR's.

**Limits of this test.**

- One urban scene in winter, with only 4 merged classes; our forest, water and farmland classes are not tested.
- Aerial images resampled to 20 cm, not drone images.
- One FLAIR seed per start model; 3 repetitions per k.
- The 300 steps were not tuned; more steps might help larger k.
- Car and clutter are not scored.

## 16. Conclusions

1. **Yes, SAM 3 gets better with NIR.** The gain is small overall (+0.0095 mIoU) but extremely consistent: every seed, 15 of 16 regions, and a control experiment showing it comes from the NIR information itself.
2. **For vegetation mapping, the gain is what matters.** Forest classes gain +0.02 to +0.06 IoU, and on the vegetation and water classes SAM 3 with NIR beats IGN's dedicated FLAIR-HUB model.
3. **The simple route is the best route.** Adding NIR as a 4th input channel, starting from zero, is slightly better, steadier and simpler than the VegSAM-style NDVI adapter. **For the EU drone stage we recommend the 4th-channel model.**
4. **A big pretrained model plus a small fine-tune is competitive.** Training about 2% of SAM 3's parameters on a quarter of the data brings it within 0.006 mIoU of a specialist trained from all of FLAIR-HUB.
5. **Training-free few-shot is not the way for land cover; few-shot fine-tuning is.** Exemplar-based SAM barely beats "predict everything", while the fine-tuned model reaches 0.63. For the drone data, we adapt the fine-tuned model with a few labelled images.
6. **NDVI and Shannon belong in the model's input or output, not in hand-made masks.** NDVI rules break across campaigns; the information helps when the model learns it. Shannon diversity works well as an output indicator (r = 0.92), but it can't show the vegetation-type errors that NIR fixes.
7. **The main risk for the drone transfer is how NIR is recorded.** On the same surface (roads), FLAIR's own flight campaigns differ about 3× in how bright NIR is relative to red, and the region with by far the most unusual NIR (D085_2019) is the only region where both NIR routes lost. Moderate differences did not cost anything across the other 15 regions (section 7), so the danger is a very different NIR, not every new campaign. Potsdam showed a second danger: a different season. There, NIR cost 0.020 mIoU without local training, and rescaling the bands did not help.
8. **A few labelled local images fix the transfer.** On Potsdam, one labelled 100 m × 100 m piece raised the mIoU from 0.68 to 0.76, and 20 pieces to 0.81. With 5 or more pieces NIR helps again, and from 5 pieces on, starting from plain SAM 3 works as well as starting from our FLAIR model (with 1 piece it is 0.023 worse). **The plan for the drone data: FLAIR-trained RGB + NIR model, about 5 labelled pieces, a short fine-tune.**

## 17. Limits

- **Three seeds** per arm. Enough to see that the gains are consistent, not enough for a precise estimate of seed-to-seed variation.
- **The intervals cover test-image sampling only.** Training randomness is judged from the per-seed results.
- **The IGN comparison uses seed 0 of our arms** and compares model + training recipe, not architectures.
- **One dataset (France, 20 cm aerial images, 2019–2022).** The drone data will have a different resolution, camera and NIR scale.
- **The per-region tables are descriptive.** 16 regions and several comparisons, no correction for multiple testing; the D085_2019 explanation rests on one region (the radiometry check found no general relation).
- **The few-shot benchmark is preliminary:** a 250-patch toy subset, RGB only, laptop run; SAM 1 missing, SAM 3 5-shot incomplete.
- **The Shannon analysis uses class shares only.** It says nothing about where the classes are, and the index ignores which classes are confused.
- **The training curves show training loss only;** there was no separate validation set during training.
- **The Potsdam test (section 15) is one winter city with 4 merged classes,** aerial images resampled to 20 cm, one seed per start model.
- **We did not tune anything per arm.** All arms use the same learning rate and schedule; an arm might improve with its own tuning. This is fair (no arm got extra help) but means the differences are for this recipe.

## 18. Next steps

- **Find out the final EU test dataset** (name or link). It decides whether the pilot runs on mDRONES4rivers or on ICAERUS data.
- **Drone pilot (section 14):** convert, run zero-shot, label 15–20 tiles, then few-shot fine-tuning with k = 1, 3, 5. The Potsdam test (section 15) suggests labelling at least 5 pieces of 100 m × 100 m and comparing RGB with RGB + NIR at each k; the Potsdam scripts (`scripts/potsdam_fewshot.py`) can be reused for this.
- **NIR robustness (running since 30 Nov):** the RGB + NIR model trained with a random NIR brightness factor (×0.6 to ×1.6) per training image, 3 seeds, otherwise identical to the RGB + NIR runs. Fixed in advance: does it cost anything on the FLAIR test set, does it help on Potsdam, and does it lose less when the test images' NIR is scaled by ×0.6 or ×1.6? Expectations are modest: on Potsdam the problem was the season, not the scale (section 15), and moderate NIR differences did not cost anything across FLAIR's regions (section 7).
- **Optional:** the 4th arm `rgbi_ndvi` (NIR channel *and* NDVI adapter) would complete the 2 × 2 design. Given that the adapter adds little on top of NIR as a channel, it is low priority.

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
- **Shannon index (H):** −Σ pᵢ ln pᵢ over the class shares of an area; 0 = one class, higher = more and more evenly mixed classes.
- **Few-shot:** learning a class from a handful of labelled examples. *Training-free* few-shot gives the examples to a frozen model; *few-shot fine-tuning* trains briefly on them.
- **Zero-shot:** using a trained model on new data without any training on that data.
- **k (shots):** the number of labelled pieces used for few-shot fine-tuning; a Potsdam piece is 500 × 500 pixels = 100 m × 100 m.
- **Repetition:** the same few-shot experiment with a different random choice of labelled pieces.
- **Support / query / episode:** the labelled example image(s), the image to segment, and one such task.
- **"Predict everything" (all_fg):** a trivial baseline that marks the whole image as the class.
- **IGN:** Institut national de l'information géographique et forestière, the French mapping agency that made FLAIR-HUB.

Sources: mDRONES4rivers record (Zenodo 10.5281/zenodo.5828865, Rock et al., CC BY 4.0); ICAERUS dataset list (github.com/ICAERUS-EU/Zenodo_Datasets); FSS-SAM3 (Tsai, Lin & Wang, arXiv 2604.05433); FLAIR-HUB paper (arXiv 2506.07080) and IGN's split files (github.com/IGNF/FLAIR-HUB); IGN model cards on Hugging Face (IGNF/FLAIR-HUB_LC-A_RGB_swinbase-upernet, IGNF/FLAIR-HUB_LC-A_IR_swinbase-upernet; licence etalab-2.0); ISPRS 2D semantic labelling benchmark, Potsdam (www.isprs.org/resources/datasets/benchmarks/UrbanSemLab; research use, cite the benchmark); VegSAM (Wu, Li & Hong, CVPRW 2026) for the NDVI adapter idea; SAM 3 (Meta, SAM License). All results: our runs on the shared GPU server, November 2026.
