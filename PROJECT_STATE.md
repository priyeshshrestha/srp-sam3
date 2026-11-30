# PROJECT STATE — full handoff

## 2026-11-30 (night) — A3 poster as an editable draw.io file

- `presentation/build_poster.py` -> `presentation/out/poster/SRP_Group7_Poster_A3.drawio` (+ `poster_preview.png`,
  approximate render that flags text overflow); copy in `deliverables/`. User's choices: new title + subtitle, A3, Georgia,
  FLAIR only (no Potsdam), style of their draft kept, icons removed.
- The user's draft (image) had errors, all replaced by computed values: control sd (0.0020, not 0.0030), per-class bars
  (coniferous +0.057, water level, plowed land lowest), architecture ("SAM 3 frozen -> mask decoder", "RGB+NDVI 4xHxW"),
  "per-class mIoU" -> IoU, and AI-looking sample/prediction images and legend colours (now real FLAIR patches, real
  predictions of rgb_s0/rgbi_s0 on D076-2019 UA-S1-31_2-1, official FLAIR-HUB colours). Correct in the draft: 300
  episodes, SAM 2.1, pixel acc 0.772 (seed mean), main mIoUs. Added: predict-all baseline (0.293) beside the few-shot
  numbers, fairness caveat, references + licence acknowledgements (FLAIR-HUB etalab-2.0, SAM License).
- sd on the poster = np.std (ddof 0), as train_report / the complete report.
- Revision (user): model diagram redrawn as a left-to-right "Overall framework" (inputs -> patch embedding incl. new
  NIR filters -> frozen ViT blocks with LoRA, dashed NDVI adapter -> semantic head with frozen text encoder -> real
  predicted class map); whole patch embedding marked trained (0.1x lr, model_explained 4.3). Key takeaways removed;
  conclusion full width; method steps moved to the left column; tables plain (rules only, no fills); subheads plain.
- Revision 2 (user): Method + framework merged into one right-column "Methodology" (input-variant column -> patch
  embedding -> frozen ViT + LoRA -> semantic head/text encoder -> habitat map; dashed NDVI adapter and dashed "next:
  few-shot adaptation to drone data" box, no Potsdam numbers; NDVI/NGRDI formulas; plain Dataset + Training setup
  tables from summary.json setup; fairness note). Training-loss charts moved to the left column.
  Not copied from the user's sketch: "SAM 3 frozen -> mask decoder" and "RGB+NDVI 4xHxW" (both wrong for our model).
- A1 (user): `--paper A1` (now the default; `--paper A3` still works and is unchanged, preview md5-identical) writes
  `SRP_Group7_Poster_A1.drawio`, page 2339 x 3311. The layout stays in A3 units and is scaled x2 at output
  (positions, font sizes, line widths, padding); charts at 600 dpi, FLAIR patches at their native 512 px, header
  strip x2, so print sharpness matches A3. The prediction panels come from train_report's figure (~400 px each),
  about 200 dpi at A1. Preview: `poster_preview_<paper>.png`. Both files in `deliverables/`.

## 2026-11-30 (late) — NIR robustness arm running; new project title

- **Title (user's choice):** "Few-Shot Habitat Mapping for Biodiversity Monitoring", subtitle "Adapting SAM 3 with
  Near-Infrared to New Aerial and Drone Imagery". In the deck (title slide + footer), speaker script, PDF footers and the
  report bylines; all PDFs + deck rebuilt. `docs/group_update.md` (19 Nov status) left as it was.
- **`rgbi_nirjit`** (see CLAUDE.md rule; plan approved by the user: 3 seeds, gain x0.6-x1.6): code in `train/data.py`
  (`scale_nir`, `nir_gain`, `NIR_GAIN`), `eval_sam3.py --nir_scale`, `scripts/nir_stress_report.py`, `train_report.py`
  pair `delta_nirjit_minus_rgbi`, `run_train.sh` arm. Tests: 23 training tests incl. pairing with rgbi.
- **Cluster:** code copy `~/srp_phase3_ctrl` (files matched HEAD before the update); `OUT=./outputs/nirjit` (split +
  band order copied from `outputs/long`, identical sha 7a0f939a). Screen `nirjit`: ARMS=rgbi_nirjit SEEDS="0 1 2"
  STEPS=12000 ZERO_SHOT=0 MAX_GPUS=3 GPUS="0 2 3 4 5 6 7"; started 15:59 on GPUs 0/2/3 (~25 h + ~7 h full-test eval).
  Screen `nirstress` = `outputs/nirjit/stress_worker.sh` (GPUs 4-7 only, flock, retries): stress evals (5,000 test
  images, NIR x0.6 / x1.6) of rgbi_s0-2 now, Potsdam zero-shot rgbi_s1/s2, then per finished nirjit seed its stress
  evals + Potsdam zero-shot. Log `outputs/nirjit/stress_status.log`.
- **When done:** `train_report.py --runs` long 9 + ctrl 3 + nirjit 3 (new pair rgbi -> rgbi_nirjit, per-domain incl.
  D085); `nir_stress_report.py --arm rgbi=... --arm rgbi_nirjit=... --stress ...@0.6/1.6 --pair rgbi:rgbi_nirjit`;
  Potsdam zero-shot nirjit vs rgbi (3 seeds). Then report section + deck.

## 2026-11-30 (evening) — radiometry check with the final runs; clean-ups; PR

- `scripts/radiometry_check.py` gained `--arm NAME=run,run,run` (seed-averaged per-domain mIoU), `--pair A:B`, a NIR-only
  distance, `|road NIR/R - train mean|`, Spearman and permutation p-values (measures fixed before looking). Ran on the
  cluster CPU (`~/srp_phase3_ctrl/outputs/radiometry_final`, local copy `outputs/cluster/radiometry_final`), 4 arms x 3 seeds.
- Result: Pearson r of the per-region gain with the NIR-only distance about −0.5 to −0.58 (perm. p 0.054-0.063) for all
  three differences, BUT Spearman ~0 and the whole effect is D085_2019 (NIR distance 2.76; all others <= 1.04). Without
  D085 the sign flips (r +0.21 to +0.49; 1 of 18 post-hoc checks p < 0.05). => no general "unusual NIR loses" relation;
  only the one extreme region loses. Written into complete report section 7, conclusion 7, limits; next step removed.
- Technical report PDF rebuilt with the arrow fallback font (footer label "technical report: SAM 3 with NIR on FLAIR-HUB").
- Complete report: "Presentation" next step removed (done).

## 2026-11-30 (afternoon) — band matching on Potsdam, plain SAM 3 k = 1, deck rebuilt

- **Label-free band matching (fixed before results):** per-band mean/sd of the 24 Potsdam TRAIN tiles' images rescaled to
  those of 1,000 fixed random FLAIR training patches (`scripts/band_stats.py`, `potsdam_eval.py --match_*`; stats in
  cluster `outputs/potsdam/match/`). Potsdam R,G,B means 86-92 vs FLAIR 101-111 (lower contrast); NIR 97 vs 107.
  Zero-shot, 14 test tiles: RGB all-bands 0.6806 (Δ −0.0015 n.s.); RGBI NIR-only 0.6632 (+0.0012 n.s.); RGBI all-bands
  0.6598 (−0.0022*). **Rescaling does not fix the NIR penalty: the cause is the season (leafless trees), not the scale.**
- **Plain SAM 3 k = 1 (done ~14:50, 3 repetitions, GPUs 2 + 3):** 0.741 ± 0.031 (reps 0.757 / 0.706 / 0.762) vs FLAIR-RGBI
  0.764 ± 0.015 on the same pieces; paired **−0.0230 [−0.0373, −0.0123]***. So FLAIR training helps zero-shot AND with 1
  labelled piece (better and steadier), and its advantage is gone by k = 5. Per class at k = 1: 0.800 / 0.878 / 0.660 / 0.628
  (impervious / building / low veg / tree); 20 % of tree pixels called low vegetation (FLAIR-RGBI: 18 %).
  Filled into complete report section 15 + conclusion 8 (Next-steps bullet removed), deck slide 21, speaker script 21.
- Deck has a `--public` flag (skips `team_ids.local.txt`); `deliverables/SRP_Group7_Final.pptx` is built with it
  (checked: 0 IDs in the text). Speaker script PDF rebuilt and copied to `deliverables/`.
- Deck: `build_deck.py` now defaults to `outputs/cluster/final_report` as the main training report; new slides 20
  (4 arms + control + IGN) and 21 (Experiment 4, Potsdam: `fig_potsdam` from `outputs/cluster/potsdam/potsdam_report.json`);
  conclusion + future work updated; speaker script renumbered (24 slides) and slides 1, 19, 22, 23 rewritten (slide 19's
  examples are now the final report's D076/D071 patches). The deck in `presentation/out` and `deliverables/` was still the
  8 Nov build before this. Keynote rendering is blocked from Claude (no Apple-events permission); `presentation/preview.py`
  is the layout check.

## 2026-11-30 (day) — Potsdam written into the complete report

- `docs/complete_report.md` section 15 (new; Conclusions/Limits/Next steps are now 16/17/18): why Potsdam, preparation,
  class merge, zero-shot, few-shot setup + results, per-class, what it means (recipe for the drone data: FLAIR RGB+NIR
  model + ~5 labelled 100 m pieces + short fine-tune), limits. Also At a glance, decision table, conclusion 8, glossary,
  sources. PDF rebuilt (27 pages) and copied to `deliverables/`.
- `scripts/potsdam_report.py` now also writes per-class IoU after few-shot, where true tree pixels go (`tree_pixels_as`,
  `fewshot_tree_as`) and the paired plain-SAM 3 − FLAIR-start comparison (was computed ad hoc before; same numbers).
  Eval files copied to `outputs/cluster/potsdam/runs/` (git-ignored); report rebuilt there; `docs/potsdam_figures.py` ->
  `docs/fig/potsdam_fewshot.png`. Potsdam NDVI on the 20 cm test tiles: low vegetation 0.182, tree 0.178.
- `docs/md_to_pdf.py`: characters missing from Helvetica Neue (→, ←) are now drawn with a fallback font; before, every
  "→" in the complete report PDF printed as a blank (also in the PDF pushed on 29 Nov). Other PDFs not rebuilt
  (technical report has one "←").
- Tests: run with `.venv/bin/python` (3.11). The system `python` (3.9, old torch) fails the TinySeg eval test because its
  `torch.autocast(enabled=False)` still probes CUDA — an environment issue, not a code bug.

## 2026-11-30 (night) — Potsdam few-shot RESULTS (all 24 runs done 03:36, 0 errors)

Report: cluster `~/srp_phase3_ctrl/outputs/potsdam/report/` (copy on the Mac: `outputs/cluster/potsdam/`). 14 official test
tiles, 4 classes, 20 cm, mean ± sd over 3 repetitions (different shots; RGB and RGBI share shots per repetition):

| start model | k = 0 | k = 1 | k = 5 | k = 20 |
|---|---|---|---|---|
| FLAIR RGB (rgb_s0) | 0.682 | 0.764 ± 0.014 | 0.786 ± 0.006 | 0.806 ± 0.002 |
| FLAIR RGB+NIR (rgbi_s0) | 0.662 | 0.764 ± 0.015 | 0.794 ± 0.005 | 0.811 ± 0.003 |
| plain SAM 3, RGB+NIR (no FLAIR) | – | 0.741 ± 0.031 (run 30 Nov pm) | 0.790 ± 0.003 | 0.812 ± 0.003 |

- Paired RGBI − RGB: k0 −0.020 [−0.026, −0.014]*; k1 +0.0005 n.s.; **k5 +0.0074 [+0.0050, +0.0097]*; k20 +0.0049 [+0.0011, +0.0092]***
  -> NIR hurts zero-shot (winter, leafless trees: NDVI tree = grass) but helps again once a few local images are seen.
- Trees: 0.45 (zero-shot RGB) -> 0.64 (k1) -> 0.70-0.71 (k20). Buildings ~0.92-0.93 throughout.
- Plain SAM 3 − FLAIR-RGBI: k5 −0.0035 [−0.0091, +0.0021], k20 +0.0012 [−0.0031, +0.0051], both n.s. -> with >= 5 labelled
  pieces, FLAIR pre-training adds nothing measurable on Potsdam; its value is zero-shot (plain SAM 3 text-only was 0.18 on
  FLAIR) and k = 1 (−0.0230*, see the afternoon entry). k = 1 varies a lot with WHICH piece is labelled (0.748-0.776).
- Caveats: one FLAIR seed per start model; 300 steps fixed a priori; urban winter scene, 4 merged classes.

## 2026-11-29 (late) — Potsdam: zero-shot done, few-shot batch running

- Claude now runs commands on the cluster itself via `ssh` (key auth; rsync stays blocked -> files go as `tar | ssh 'tar x'`).
- Data: Potsdam.zip (13.3 GB, ISPRS seafile, public benchmark password) in `~/potsdam_raw`; only 4_Ortho_RGBIR + 5_Labels_all
  unpacked. Prepared `~/potsdam_20cm`, `~/potsdam_10cm` (38 tiles; NDVI(tree) - NDVI(impervious) 0.17-0.27 everywhere = band 4 is NIR;
  preview colours natural = R/B correct). Label file 4_12 has noisy colours -> nearest legend colour within 64 per channel
  (100 % of 4_12, 0.7 % of 6_7, 0 elsewhere; recorded in the manifest). **Potsdam was flown in winter: leafless trees.**
- **Zero-shot (seed 0, 14 test tiles, 4 classes):** 20 cm RGB 0.682, RGBI 0.662, Δ −0.020 [−0.026, −0.014]; 10 cm RGB 0.692,
  RGBI 0.668, Δ −0.023. Buildings 0.90-0.92, trees only 0.40-0.48 (half of tree pixels -> low vegetation). Cause: Potsdam NDVI
  tree 0.18 = low vegetation 0.19 (leafless), while in FLAIR summer trees have clearly higher NDVI than grass -> the learned
  NIR cue misleads. Reports: `~/srp_phase3_ctrl/outputs/potsdam/report_zeroshot`.
- **Few-shot batch started 29 Nov 23:24** on GPUs 2,3,4,5 (GPU 1 left free on request; GPU 0 is someone else's): screens
  `pfs_gpu2..5`, worker `outputs/potsdam/fewshot_worker.sh` (retries on OOM), 24 runs: {rgb_s0, rgbi_s0} x k {1,5,20} x rep {0,1,2}
  + plain SAM 3 (`--init_base rgbi`) x k {5,20} x rep {0,1,2}; 300 steps (~7.45 s/step) -> ~39 min/run, done ~03:20.
  Logs `outputs/potsdam/logs/`. Report: `python scripts/potsdam_report.py --zeroshot outputs/potsdam/zeroshot_20cm
  --fewshot outputs/potsdam/fewshot --out outputs/potsdam/report`.

## 2026-11-29 (night) — ISPRS Potsdam as a labelled stand-in for the EU drone data (code ready, not yet run)

- Decision (user): no labelling and no generic "any dataset" tool for now; instead zero-shot, then few-shot, on the public
  dataset closest to the EU drone data that HAS labels. Chosen: **ISPRS Potsdam** (5 cm, R,G,B,NIR, 38 tiles of
  6000 x 6000, full labels; 4 scored classes impervious/building/low vegetation/tree; car + clutter ignored). Plus a
  later visual-only check on mDRONES4rivers (real MicaSense drone data, no labels).
- Code (tests: `python tests/test_potsdam.py`, 9 pass, no data/GPU): `datasets/potsdam.py` (official 24/14 split, colours,
  class merging OURS_TO_POTSDAM / POTSDAM_TO_OURS fixed BEFORE any result, nested shot order), `scripts/potsdam_prepare.py`
  (5 cm -> 20/10 cm, stops on missing tiles, unknown colours or if channel 3 does not behave like NIR),
  `scripts/potsdam_eval.py` (zero-shot of a run on 500 px pieces = 100 m), `scripts/potsdam_fewshot.py` (fine-tune from a
  FLAIR run on k pieces of the TRAIN tiles, score on the 14 TEST tiles; RGB and RGBI get identical shots/augmentations),
  `scripts/potsdam_report.py` (tables, paired CIs resampling whole tiles, k-shot curve).
- Next: user downloads Potsdam via the ISPRS page (password shown as an image) -> `4_Ortho_RGBIR.zip` + `5_Labels_all.zip`
  -> cluster `~/potsdam_raw`; code copied to `~/srp_phase3_ctrl`; prepare 20 cm + 10 cm; zero-shot rgb_s0 / rgbi_s0 (from
  `~/srp_phase3/outputs/long/train/runs`); look at results; THEN few-shot k = 1, 5, 20 x 3 repetitions x {rgb, rgbi}
  (~18 runs x ~40 min).
- Claude running ssh/rsync from the Mac: SSH key set up by the user and allow rules added, but every ssh/rsync call
  (even local `rsync --version`) is still denied -> a restart may fix it; otherwise the user pastes commands.

## 2026-11-29 (evening) — complete report, Shannon output, loss curves, drone-data assessment

- `docs/final_results.md` renamed to `docs/complete_report.md` (PDF `Group7_Complete_Report.pdf`, 22 pages; in `deliverables/`):
  goals + decision table, loss curves (`docs/loss_figures.py`), Shannon, few-shot benchmark, NDVI masks + radiometry, EU drone.
- **Shannon as output** (`scripts/shannon_check.py`, CPU, from eval.npz): predicted vs true patch H, r = 0.92 for all models;
  SAM 3 overestimates H (+0.045 RGB, +0.056 RGBI); MAE 0.140 (RGB) vs 0.140 (RGBI, Δ −0.0004 n.s.); NDVI adapter −0.0014* but
  control −0.0010* (adapter, not NIR); IGN NIR-R-G best (−0.0071*). NIR fixes vegetation-type confusions the index can't see.
  **Shannon as input: decided against** (no new information beyond R+NIR; control showed hand-made indices add nothing; ~1.5 GPU-days).
- Loss curves: clean, still sloping at the end; paired diff: RGBI ~−0.01 from step ~1500, NDVI adapter only after ~6000, control ~0;
  NDVI adapter lowest train loss (0.359) but not best on test (hint of slight overfit; no validation loss tracked).
- Few-shot benchmark (toy subset, preliminary): SAM 2 1-shot 0.266 < all_fg 0.293; 5-shot 0.345 (0.301); oracle 0.601; SAM 3 1-shot
  0.334 (0.293), 34 % empty; SAM 3 5-shot incomplete (79/120). NDVI gate hurts both (SAM 2 0.266→0.206, SAM 3 0.334→0.212);
  NDVI read-out r 0.73/0.86, local Shannon-of-NDVI read-out r 0.68/0.80.
- EU drone candidates checked: mDRONES4rivers (Zenodo 5828865; MicaSense B,G,R,RE,NIR at 25 cm, 8 ha, 2019-2020, CC BY 4.0, NO labels)
  and ICAERUS (github.com/ICAERUS-EU/Zenodo_Datasets; Mavic 3M vineyards etc., no land-cover masks). Pilot plan + 12-class labelling
  scheme (FLAIR ids 1-12, 0 = unlabelled) in report section 14. **Open: the name/link of the final EU test dataset.**

## 2026-11-29 — FINAL training results (4 arms x 3 seeds, 12k steps, full test set) + IGN on the full test set

- Write-up: `docs/final_results.md` -> `presentation/out/Group7_Final_Results_NIR.pdf` (figures from `docs/final_figures.py`,
  reading the report JSONs; copy in `deliverables/`). Report files (git-ignored): `outputs/cluster/final_report/`
  (`summary.md/json` from train_report.py over 12 runs, `ign_comparison.md/json` from compare_ign.py).
- mIoU (mean ± sd over seeds 0-2): RGB 0.6220 ± 0.0030; RGB+NIR channel 0.6314 ± 0.0003; NDVI adapter 0.6300 ± 0.0017;
  visible-index control (NGRDI) 0.6218 ± 0.0020. Paired (3 seeds pooled, 50,700 images): RGBI − RGB +0.0095 [+0.0082,
  +0.0108]; NDVI − RGB +0.0080 [+0.0067, +0.0093]; control − RGB −0.0002 [−0.0010, +0.0006] n.s.; **NDVI − control +0.0082
  [+0.0069, +0.0094]** (the gain is the NIR information, not adapter capacity; positive in every seed); NDVI − RGBI −0.0015
  [−0.0025, −0.0004]. Gains in vegetation: coniferous +0.057, deciduous +0.021, herbaceous +0.017 (RGBI). RGBI gains in
  15/16 test regions (10 significant, none significantly negative); NDVI 12/16 (3 significantly negative: D015 = adapter
  effect, control loses too; D022; D085). D085_2019 (brightest NIR in the radiometry check) is the only region where both
  NIR routes lose. Recommendation for the drone stage: the 4th-channel model.
- IGN on all 50,700 images: RGB 0.6345, NIR-R-G 0.6368 (outside-12 choice 0.05 % / 0.08 %). Seed 0 of our arms vs IGN NIR-R-G:
  RGBI −0.0058 [−0.0084, −0.0034] (12 classes), **+0.0045 [+0.0022, +0.0067] on the priority classes**; IGN NIR effect
  +0.0023 n.s. (priority +0.0126). IGN leads on bare soil, vineyard, plowed land; SAM 3 + NIR on coniferous, deciduous,
  brushwood.
- **Verified: our test split IS IGN's official FLAIR-HUB test set** (same 16 domains, 50,700 patches; none of them in IGN's
  TRAIN/VALID csv in github.com/IGNF/FLAIR-HUB `csv/FLAIR-HUB_FULL.zip`). No leakage in the IGN comparison.
- Fast-batch claims that did NOT hold: NDVI +0.052 (-> +0.008), pervious collapse (0.573 everywhere without focus = the focus
  was the cause), vineyard NIR loss (-> 0.000), adapter beats RGBI (-> reversed), SAM3 −0.11 behind IGN (-> −0.006),
  D085 +0.031 (-> −0.015). Coniferous gain confirmed. Correction banner added to docs/update_2026-11-27.md.
- Ops 28-29 Nov: freed GPUs 1 and 5 for other students (rgb_ngrdi_s1 stopped at ~11,240 with cap 2, resumed later; cost
  ~10 min of work). The long queue had died at 27 Nov 22:08 (most likely a too-broad pkill during the fast cleanup),
  leaving bare trainers; evaluations were run by a flock-guarded waiter. All 12 runs DONE 29 Nov.
- Open: radiometry_check.py with the final runs (does radiometric distance predict the per-region NIR gain?); drone-stage NIR
  augmentation / histogram matching; optional rgbi_ndvi; update the deck.

## 2026-11-28 — control arm `rgb_ngrdi` implemented (NDVI vs adapter capacity)

- Same adapter as rgb_ndvi (same init, same x5 lr, RGB-only ViT), fed NGRDI = (G-R)/(G+R) instead of NDVI: no NIR.
  `train/data.py` ADAPTER_INDEX / adapter_index(); `Sam3Semantic(adapter="ndvi"|"ngrdi")` (old `ndvi=True` still works);
  report pairs delta_rgbngrdi_minus_rgb and delta_rgbndvi_minus_rgbngrdi. Real-weights checks: control == RGB at step 0
  (0.0); LoRA init == rgb; adapter init == rgb_ndvi; rgb_ndvi output identical to the committed code (0.0, non-zero adapter).
  Tests: 19 training, run_train.sh end-to-end with 5 arms, all others pass.
- Deployment: run from a SEPARATE code copy on the cluster (~/srp_phase3_ctrl, OUT=./outputs/ctrl, split.json copied from
  outputs/long) so the running long batch never reads changed files; combined report = train_report.py over the 9 long
  runs + 3 ctrl runs (same split, same full test set, same data path -> paired).

## 2026-11-27 — fast batch partial result + IGN reference models

- Fast batch (1 seed, 2000 steps, TEST_LIMIT 2000, focus 5 6 7 8 10): queue died ~19 Nov 02:06 (no error; session ended),
  `rgb_ndvi_s0` stopped at step 1440 (checkpoint 1427), must be resumed (in screen). Partial report rgb vs rgbi:
  mIoU 0.5057 vs 0.5192, Δ +0.0135 [+0.0014, +0.0250]; priority +0.0098 [+0.0001, +0.0197]. **pervious_surface IoU
  0.002 (RGB) / 0.098 (RGBI)** (0.545 in the 4k run) -> ~60 % of the Δ; without it Δ ≈ +0.006. Vineyard −0.094*.
  Coniferous +0.046* (consistent with 4k +0.065). Cause of the pervious collapse unknown (2000 steps vs focus vs
  'lawn'/'grass' prompts) -> confusion checked: SAM3 RGB predicts pervious on 0.01 % of pixels (true 5.4 %, IGN 5.8 %);
  true pervious -> herbaceous 0.37 / bare soil 0.27 / impervious 0.22 => model learned to say "no" (focus suspected; the same
  phrase gave 0.545 unfocused at 4k).
- Fast NDVI adapter (rgb_ndvi_s0, resumed from step 1427): mIoU 0.5576 (prio 0.6016) vs RGB 0.5057 / RGBI 0.5192 / IGN IRG
  0.6331 (prio 0.6212). Δ vs RGB +0.0519 [+0.0390, +0.0648], prio +0.0244 [+0.0138, +0.0353]; vs RGBI +0.0385, prio
  +0.0146 (all CIs exclude 0). Pervious 0.358 = >half of the 12-class gain (one seed: not attributable). Open: NDVI or extra
  capacity? Proposed control (not implemented): same adapter fed a visible-only index, e.g. (G-R)/(G+R).
- Mistake 27 Nov: fast resume command lacked SEEDS="0" -> 6 extra fast runs (s1/s2) started, killed, moved to
  outputs/fast/train/runs_extra_unfinished (unused). Always set SEEDS and MAX_GPUS explicitly.
- **LONG BATCH STARTED 27 Nov ~22:00** (screen `long`): OUT=./outputs/long ARMS="rgb rgbi rgb_ndvi" SEEDS="0 1 2"
  STEPS=12000 ZERO_SHOT=0 MAX_GPUS=3, no PRIORITY, full test set (50,700). Reuses the 6 finished 12k rgb/rgbi runs (data path
  without focus unchanged since 2dfbc24 -> exactly paired; settings check passed). rgb_ndvi_s0/s1/s2 on GPUs 5/7/4 at
  ~7.8/8.5-10.8/13.9 s/step -> ~26-46 h + eval. Next: IGN models on the full test set; decide visible-index control arm and
  rgbi_ndvi. Write-up: docs/update_2026-11-27.md -> presentation/out/Group7_NIR_Update_2026-11-27.pdf.
- **IGN reference** (`scripts/eval_ign.py`, `compare_ign.py`): IGN's own model cards: LC-A RGB Swin-B 64.05 vs LC-A IR
  (bands [4,1,2] = NIR,R,G; blue dropped) 64.13 mIoU over 15 classes. Our rebuild loads strictly, output identical to
  IGN's FLAIR_HUB_Model (max diff 0.0, both models); IGN builds the decoder with in_channels=1 (unused raw-input FPN
  stage). Toy sanity (40 test patches, D044/D068): IRG 0.780, RGB 0.766; unrestricted argmax outside 1-12 on 0.06 %.
  LPIS (any level) judged unsuitable: crop types, 77 % background, aerial-only LPIS-A 24.4 % mIoU at level 1.
- `scripts/radiometry_check.py` (2026-11-27): measures whether campaigns differ radiometrically (per class and band,
  between- vs within-domain sd; impervious = season-independent detector) and correlates each test domain's colour distance
  from the train domains with per-domain mIoU / Δ. Toy check only so far (NIR ratio 1.1-1.5, RGB 0.7-0.9 on 10 toy domains;
  not our split). Fix to consider if real: per-band photometric augmentation (paired rng). Not before the pervious question.

## 2026-11-24 — model explainer written (`docs/model_explained.md`, PDF Group7_Model_Explained.pdf)

- Measured on facebook/sam3: total **840,376,374** params (not 840.6 M; no shared weights). Trainable: rgb 16,304,641,
  rgbi 16,505,345, rgb_ndvi 18,672,129 (rgbi_ndvi = rgbi + 2,367,488).
- **Finding:** the pixel decoder's 3rd conv stage (`mask_decoder.pixel_decoder.conv_layers[2]` + `norms[2]`, 590,592 params)
  never runs (3 FPN inputs -> 2 loop iterations; checked with hooks), so it is "trainable" but never updated. Harmless
  (same in every arm); the parameters that actually change are 15.71 M (rgb) / 15.91 M (rgbi) / 18.08 M (rgb_ndvi).
- Verified again: rgbi_ndvi at step 0 == rgb at step 0 (max diff 0.0). FPN neck (7.8 M) and position embedding are
  frozen by choice (untested alternative).

## 2026-11-18 — VegSAM-style arm + data focus added (for the supervisor meeting at 12:00 on 19 Nov)

- **New arms `rgb_ndvi` (VegSAM-style: RGB into the ViT, NIR only via the adapter) and `rgbi_ndvi` (raw NIR channel +
  adapter)**; fast batch runs all four arms (2x2). The adapter: NDVI -> patch embed
  (14x14, to the ViT token grid) -> per-block MLP (1024->64) -> GELU -> shared MLP (64->1024, zero-init) -> added to
  every ViT block's output (32 blocks; 2.37 M extra trainable params; adapter lr x5, fixed a priori). Verified on the
  real SAM 3: output at step 0 identical to `rgbi` (max diff 0.0); gradients reach all parts with checkpointing on.
  Paper read in full (CVPRW 2026): VegSAM adds NDVI at every block, LoRA Q+V rank 4, 4->3 channel fusion module,
  prompt-free tree token + hierarchical decoder; its own ablation: NDVI adapter ~ +0.3 IoU on top of RGB-NIR input.
- **Data focus** (`PRIORITY`, `scripts/make_focus.py`): training patches drawn with replacement with weight
  floor(0.1) + share of priority-class pixels; priority classes prompted first. Default priority 5 6 7 8 10 (water,
  coniferous, deciduous, brushwood, herbaceous) = my suggestion, NOT a group decision. Toy check: priority pixels seen
  53 % -> 77 %. Test set unchanged (complete official). Classes are not merged into "other" (kept comparable).
- **Plan:** fast batch (`OUT=./outputs/fast`, STEPS=2000, 1 seed, 3 arms, TEST_LIMIT=2000) for the meeting; long batch
  (`OUT=./outputs/long_focus`, STEPS=12000, 3 seeds x 3 arms) in the background. Fast numbers are NOT comparable to the
  old 4k/12k runs (different steps, focus, test subset); compare within a batch only.
- **Season check, REAL split (2026-11-19, `scripts/season_check.py`, 21 train + 16 test domains, <=20 patches/domain):** all
  flights day 124-287 (May - mid Oct), no leaf-off. Train day 124-264 (median 225), test 125-287 (median 208). THREE test
  domains are later than any train domain: D012-2019 (272), D022-2021 (282), D064-2021 (287); test also has 2022 (D073).
  Class-mean pseudo-NDVI (8-bit DN) differs a lot between domains (deciduous 0.13-0.42, sd 0.07), but deciduous > herbaceous in
  37/37 domains (gap 0.11-0.35). r(day, NDVI) = +0.27 conif (p 0.14), +0.20 decid (0.24), +0.12 herb, +0.10 agri: not
  distinguishable from zero. => date alone does not explain domain differences; check the late test domains in the
  per-domain report table. `train_report.py` has that table (mIoU of both arms, paired delta + CI, date if `--dates`;
  run_train.sh passes `$T/season/patch_dates.json` when it exists). Full write-up: docs/technical_nir_training.md 8.7.
- **KNOWN LIMITATION:** `train_report.py` only builds its comparison sections when a seed has BOTH `rgb` and `rgbi`
  (`seeds = rgb & rgbi`). A batch of only `rgb` + `rgb_ndvi` runs and evaluates but the report says "no paired comparison"
  and writes no figures. Always include `rgbi` in `ARMS` (verified: `rgb rgbi rgb_ndvi` gives all comparisons).

## RESULT 2026-10-28 — 12,000-step runs + NIR diagnostic (4,000-step models)

- **12,000 steps** (`outputs/long/train` on the cluster; report copied to `outputs/long_report/` on the Mac): RGB
  **0.6220 ± 0.0030**, RGB+NIR **0.6314 ± 0.0003**; **Δ = +0.0095 [+0.0082, +0.0108]** — identical to 4,000 steps.
  Both arms +0.016. Per class: coniferous +0.057, deciduous +0.021, herbaceous +0.017; 7/12 significant gains;
  pervious loss gone (+0.001 n.s.); only significant loss building −0.003. RGB+NIR has far lower seed spread both times.
- **NIR diagnostic** (4,000-step models, 1,000 test patches): real NIR 0.630 → flattened 0.588 → swapped 0.571
  (RGB-only 0.625); coniferous −0.21 / deciduous −0.23 IoU with NIR flattened → strong tree reliance on NIR = transfer
  risk for a different NIR camera. Filter-norm section not yet seen. Loss still falling mid-training at 4,000 steps.
- Deck now presents the 12,000-step report as main result (`--train_main_report outputs/long_report`), 4,000-step as
  comparison line; `docs/group_update.md` + `docs/technical_nir_training.md` → PDFs via `docs/md_to_pdf.py`.

## NEXT (2026-10-21) — longer training + NIR diagnostic

- **Diagnostic** (`bash run_train.sh diagnose`, `scripts/nir_diagnostic.py`): NIR vs RGB filter norms of the trained
  patch embedding (NIR started at 0, had lr x0.1), RGB filter drift from pretrained, loss per eighth of training,
  and an NIR ablation on 1,000 fixed test patches (real / flattened / swapped NIR vs the RGB-only model).
- **Longer runs**: same recipe, `STEPS=12000` (~2.5 epochs of the 37,900 train patches vs <1), in `OUT=./outputs/long`
  so the 4,000-step results stay intact; `ZERO_SHOT=0`; `MAX_GPUS=2` (user: never more than the 2 most-free GPUs).
  Changing only the step count keeps "train longer" a clean question; a higher NIR learning rate is a separate run,
  decided by the diagnostic.

## RESULT 2026-10-21 — training experiment finished on the cluster (all 7 runs, 0 errors)

Official FLAIR-HUB split: 37,900 train patches (21 domains, ~100 GB download incl. test) / **50,700 test patches
(16 held-out domains)**; 4,000 steps × effective batch 8; 3 seeds; mIoU over classes 1-12.
- **SAM 3 zero-shot (text prompts, semantic head): 0.1801.**
- **Fine-tuned RGB: 0.6062 ± 0.0021** (0.6092, 0.6048, 0.6047).
- **Fine-tuned RGB+NIR: 0.6157 ± 0.0004** (0.6162, 0.6159, 0.6151).
- **Δ(RGBI − RGB) = +0.0095, 95% CI [+0.0084, +0.0107]**, positive for every seed (+0.0069, +0.0112, +0.0104).
- Per class (mean over seeds): coniferous **+0.065** (0.555→0.620), deciduous +0.018, herbaceous +0.018, plowed
  +0.008, water +0.007, agricultural +0.007, bare soil +0.005; pervious surface **−0.011**; building −0.004,
  vineyard −0.003, impervious −0.001. Per-class CIs not in the first report → added (report-only rerun).
- First report's 10 figures were uninformative (rule picked single-class patches with per-image mIoU 0/1) →
  figure rule now requires ≥3 classes each ≥5% of the patch. Rerun of the report needed; no retraining.
- Speed on shared A4000s: 7.4–13 s per optimizer step; peak 9.2 GB (batch 2) / 5.8 GB (batch 1).
- Report rerun with per-class CIs: **8 of 12 classes gain significantly** (coniferous, deciduous, herbaceous, plowed,
  agricultural, water, bare soil, brushwood); significant losses: pervious −0.011, building −0.004, impervious −0.001;
  vineyard n.s. Report copied to the Mac at `outputs/train/report/`.
- Deck now 22 slides: proposal slide "adaptive SAM 3" replaced (when a training report exists) by Experiment 3 slides
  17–19 (method, results with Δ-per-class CI chart, rule-chosen helped/hurt figures); conclusion + future work updated;
  speaker script rewritten for 15–22 (~21–22 min). Slide 17 shows "—" for training-set size until
  `outputs/train/split.json` is copied from the cluster (or the report is re-run, which now records `setup`).

## UPDATE 2026-10-17 — training experiment: SAM 3 fine-tuned, RGB vs RGB+NIR (`run_train.sh`)

**Question:** does SAM 3 get better when TRAINED to use NIR? Frozen SAM cannot use NIR (Phase 3: CIR
input 0.286 → 0.254; NDVI gate 0.334 → 0.212), but NDVI on SAM 3 segments tracks truth (r = 0.86).
The EU UAV target data **has NIR** (user, 2026-10-17), so an RGBI model transfers to it.

**Design (verified on facebook/sam3, transformers 5.18.0 — same version as the cluster):**
- Patch embedding `vision_encoder.backbone.embeddings.patch_embeddings.projection` (Conv2d 3→1024, 14×14,
  no bias) is the ONLY 3-channel layer. Widened to 4 with NIR filters **at zero**: output identical to
  pretrained SAM 3 (max diff 0.0); NIR filters still get gradient. (Mean-of-RGB init shifts features by up to 236 — not used.)
- Trainable 16.5 M: patch embedding (lr ×0.1), LoRA r=16 on q/k/v/o of all 32 ViT layers (128 layers, B=0 →
  exact no-op at init), DETR encoder, semantic path of the mask decoder. Text encoder (353 M) dropped after
  caching the 12 `CLASS_PHRASES` features.
- Output = SAM 3's built-in `semantic_seg` head, one map per class prompt; loss BCE + Dice; test = argmax over
  12 prompts. My forward (`Sam3Semantic.encode/decode`) equals `Sam3Model(...).semantic_seg` (diff 0.0 on CPU).
- Control: RGB run of the same seed differs ONLY in channels (same images/augmentations/prompts via
  `rng([seed, item])`, same LoRA init — re-seeded after widening). Split = whole held-out domains
  (official `*test*` folder if present, else 20% of domains). 3 seeds; paired bootstrap over test images.
- Zero-shot SAM 3 (same prompts, no training) evaluated as the "what training buys" reference.
- **SAM 3's size is 840.6 M** (454 vision + 353.5 text + ~33 heads), not 860 M — deck/notes/script corrected.

**Shared cluster:** 8× RTX A4000 16 GB, all partly used by other students (free 3.6–15.4 GB on 2026-10-17).
`scripts/gpu_queue.py` starts each run on whichever GPU has enough FREE memory (measured memory model +
1.5 GB margin), one of ours per GPU, batch chosen to fit (effective batch fixed = 8); OOM (exit 3) → re-queue,
resume from checkpoint (every 10 min). Timeline: ~2 months available, runs whenever GPUs free up.
Run inside tmux: `bash run_train.sh`; progress: `bash run_train.sh status`.

**Data on the cluster (checked 2026-10-18):** only FLAIR #1 domain D041 (2,162 patches in `~/srp_phase2/data`,
`~/data/D041_2021`, and the same packed as `~/flair_dataset` tar) — one domain, unusable for a held-out-domain test —
plus the **official FLAIR-HUB split CSVs** (`~/srp_phase2/data/splits/FLAIR-HUB_{TRAIN,VALID,TEST}.csv`).
FLAIR-HUB on Hugging Face (`IGNF/FLAIR-HUB`, public) has per-domain zips: AERIAL_RGBI 74 domains = 241 GB,
AERIAL_LABEL-COSIA = 1.8 GB. `scripts/download_flair_hub.py` fetches all official TEST domains + train domains up to
`--budget_gb` (default 100), and `make_split.py` uses the official CSV split (`hub_csv`, VALID unused). Home is a
shared 40 TB NFS with 5.6 TB free (87% used); the GPU server reaches huggingface.co. Use env `srp311` (the `srp` venv's
torch 2.14+cu130 cannot use the 12.2 driver; run.sh/run_train.sh now refuse that).

**Verified locally:** a real SAM 3 RGBI training step on toy FLAIR (forward + backward + step, MPS). Needed
own gradient checkpointing (HF refuses it for Sam3VisionModel) on ViT **and** DETR-encoder layers (the
DETR encoder's 5184-token attention OOMed a 20 GB Mac otherwise). **Not yet measured:** memory and speed on
A4000s (the probe stage of `run_train.sh` measures it first).

## UPDATE 2026-10-01 — first REAL runs on FLAIR-HUB (Mac), final-phase deck generator

**Data on the Mac now:** `data/FLAIR-HUB_TOY` (from `scripts/download_toy.sh`, 1.5 GB extracted): 250 aerial
RGBI patches from **10 domains** (D006, D012, D032, D038, D044, D051, D068, D069, D083, D085; 2019–2021).
Multi-domain, so episodes are genuinely **cross-domain** (Phase 3's data was one domain).

**Findings, all measured on the files:**
- `download_toy.sh` fetches **FLAIR-HUB**, not FLAIR #1: different layout (`*_AERIAL_RGBI_*` / `*_AERIAL_LABEL-COSIA_*`,
  no IMG/MSK), 4 bands, LZW-compressed. `run.sh` would have failed on it; the loader now supports both.
- **COSIA labels are 0–18 in a different class order** from FLAIR #1's 1–19 (e.g. HUB 12 = deciduous, #1 12 = plowed).
  Remapped on read (`HUB_TO_FLAIR1`, source: IGNF/FLAIR-HUB README), with tests.
- **FLAIR-HUB band order is R,G,B,NIR** (`check_bands.py`: soil ch0−ch2 = +20.5, water −28.8, montage unambiguous).
  FLAIR #1 still unverified on files; the legacy loader's B,G,R assumption means **Phase 3 very likely ran on
  colour-swapped images**. Run `bash run.sh check` against the cluster's FLAIR #1 copy to settle it.
- Episodes: 300 (12 classes × 25), support and query from different domains, 5 supports stored per episode.
  Vineyard (13 eligible patches) and plowed land (12) reuse ~10–11 distinct queries; other classes 17–24.

**Real results (preliminary: FLAIR-HUB toy subset, Apple M1 Pro GPU):** see `outputs/report/summary.md`,
`outputs/report/all_arms/summary.md` and `outputs/ndvi/*.json`. Filled in below once all arms finished.
- SAM 2.1 Hiera-S, 1-shot: class-accumulated mIoU **0.266** (300 episodes).
- NDVI read-out from SAM 2 segments: segment-NDVI vs ground truth r = 0.73 (|err| 0.08); **the support-derived
  NDVI gate hurts** (0.266 → 0.206) — an NDVI range learned in one domain/date does not transfer to another.
- **SAM 1 not run on the Mac** (checkpoint download not permitted here) → run on the cluster.

**New code:** arms in `run_model.py`/`run.sh` (`ARMS="1shot 5shot oracle text"`, `K5_PER_CLASS`),
`scripts/ndvi_indicators.py`, `presentation/build_deck.py` (+ `render_keynote.sh`). The deck is generated from
the runs only — no hand-typed or placeholder results; a model/arm that has not run is marked pending.

## UPDATE 2026-09-30 (evening) — restart: SAM 1 vs SAM 2 vs SAM 3 on FLAIR, RGB only

**Current goal (supersedes the ecological-priors framing below until this is done):** run SAM 1,
SAM 2 and SAM 3 on the same FLAIR RGB episodes, one-shot and training-free, and produce metrics
and qualitative figures that say which model is best on this dataset. Nothing else for now — no
NIR, NDVI, Shannon, composites, or elevation.

### What exists (all tested without data/GPU; `bash run.sh` is tested end to end on synthetic TIFFs)

**Run it on the cluster:** `bash run.sh check` (preflight) → `bash run.sh` (or `sbatch run.sh`). It stops with
instructions if the band order cannot be decided; set `BAND_ORDER=rgb|bgr` after reading `outputs/band_check.png`.
Outputs: `outputs/report/summary.md`, `outputs/report/figures/` (10 images), `outputs/report.tar.gz`.

| File | Role |
|---|---|
| `run.sh` | The one command: tests → data → band order → per-model preflight → episodes → smoke + full runs → report |
| `datasets/flair_rgb.py` | RGB-only loader. `band_order` (`rgb`/`bgr`) is a **required** argument, no default. |
| `scripts/check_bands.py`, `evaluation/bands.py` | Band-order decision: soil/water colour statistics + rgb/bgr montage; None when unsure. |
| `evaluation/episodes.py`, `scripts/make_episodes.py` | One fixed episode list; data-only eligibility; `auto` domain mode; refuses stale files. |
| `models/persam.py` | Shared prototype-matching front end for SAM 1 and SAM 2 (adapters per model). |
| `models/sam3_fss.py` | SAM 3 via Hugging Face `transformers` + the FSS-SAM3 canvas (`models/canvas.py`). |
| `scripts/run_model.py` | One model over the episode list; `results.jsonl` + packed masks; resumable; episode-hash guard. |
| `scripts/preflight.py`, `scripts/prefetch_weights.py` | Fail-fast checks in each model's own Python env; SAM 3 weight caching. |
| `evaluation/metrics.py`, `evaluation/report_lib.py`, `scripts/report.py` | Tables, empty-prediction rate, paired bootstrap, baselines, 10 rule-selected figures. |
| `models/mock.py` | Colour-threshold stand-in to test the pipeline. **Not a model**; flagged in the report. |

**Deleted (recoverable from git history, last in commit `f16b797`):** `scripts/evaluate_sam3.py`,
`scripts/visualize_flair_predictions.py`, `scripts/inspect_flair.py`, `models/spectral.py`, `tests/test_spectral.py`
and the old `run.sh`. Kept as legacy dependencies: `datasets/flair.py`, `ecological/`, `tests/test_flair.py`.

### Verified so far (2026-09-30, on the Mac, synthetic scenes only — NOT FLAIR, not performance)
- Real SAM 2 (Hiera-S) and real SAM 3 (`facebook/sam3` via transformers, Python 3.11, MPS) run through
  `run.sh` together, each from its own interpreter, and produce a combined report.
- SAM 3 returned **no query mask at all** on flat full-height colour stripes (empty-prediction rate 100%) but
  segmented a disk scene correctly (IoU 0.99). Expect SAM 3 to struggle on "stuff" classes; the report shows the
  empty-prediction rate so this is visible rather than buried in the IoU.
- SAM 1: adapter written and covered by the fake-model tests, **never run on real weights** (no checkpoint on the Mac).

### Protocol decisions (and why)
- **One episode file for all models** → comparisons are paired; bootstrap CIs resample episodes within class.
- **Eligibility depends only on the data**: class covers 2%–90% of BOTH patches; support ≠ query;
  `--domain_mode auto` (default) = cross-domain when the data has >= 2 FLAIR domains, else same-domain with a loud warning (also recorded in the report). The old rule that dropped supports
  with no 500 px–60% connected component was model-specific and is gone (SAM 3 falls back to the
  whole-class box and flags `box_fallback`).
- **Metrics**: class-accumulated mIoU (standard few-shot) is the headline; mean-of-episodes mIoU and
  FB-IoU are reported next to it. `all_fg` (predict the whole patch) and `empty` baselines are listed
  in every table — a model that does not beat `all_fg` on a class has shown nothing there.
- **Figures**: chosen by a fixed rule *after* all runs (largest disagreement / all succeed / all fail,
  with a minimum-coverage guard so a tiny target cannot look like a model failure). Not hand-picked.
- **Fair-comparison caveat, stated up front:** SAM 1/2 use PerSAM-style prompting; SAM 3 uses the
  canvas + one exemplar box. The headline therefore compares *model + its best-available few-shot
  recipe*, not the bare encoders.

### Open / unverified
- **BAND ORDER.** The IGN Hugging Face dataset card says aerial channels are "Red, Green, Blue, NIR,
  nDSM"; the repo's old loader assumed B, G, R with no source. If the card is right, **every Phase 3
  number was produced from a blue/red-swapped image** (and its NDVI from the wrong band). Treat all
  Phase 3 numbers below as **unverified pending `check_bands.py`**. The toy set came from FLAIR-HUB,
  whose order may differ from FLAIR #1.
- **SAM 3 on the cluster is unverified.** The Hugging Face route needs only Python >= 3.10 and ran on the Mac
  (Python 3.11, MPS), so the cluster's Python 3.11 is likely fine; its CUDA 12.2 driver with a recent torch wheel
  is the remaining question. The ">= 3.12 / CUDA >= 12.6" requirement seems to belong to the native `sam3`
  package, which this repo does not use.
- SAM 2 and SAM 3 verified on real weights on synthetic scenes only; **SAM 1 never run on real weights.**
- ~~No FLAIR data on the Mac~~ (superseded 2026-10-01: FLAIR-HUB toy, 10 domains, is on the Mac). The cluster
  copy is believed to be FLAIR #1 layout, one domain (D041_2021, 525 patches).
- Hugging Face access to `facebook/sam3` is approved for the team account; log in with
  `hf auth login` / `HF_TOKEN`. Never commit a token.

---

*Everything BELOW this line is the earlier (Phase 3, ecological-priors) handoff, written 2026-09-30 when the team decided to rethink the direction. It is historical: file names and commands in it refer to code that has since been removed, and its FLAIR numbers are unverified because of the band-order question above.*

---

## 0. If you read one section, read this

**The project:** few-shot semantic segmentation of habitat / land-cover classes from
multispectral aerial imagery, using ecological indices (NDVI, local Shannon entropy) as
priors. Student Research Project 2025/26, Group 7, Universität Hildesheim (ISMLL).
Supervisor **Ahmad Bdeir**; examiner **Prof. Dr. Niels Landwehr**.

**Best result to date:** **mIoU 0.2860**, 1-shot, 12 FLAIR classes, **zero training** —
frozen SAM 1 ViT-B with PerSAM-style prototype-cosine prompting, RGB input.
Up from 0.0560 for the previous architecture.

**Status:** the pipeline works. The *contribution* is the open problem. Three of the four
original novelty claims are closed by published work, and the team has decided to rethink
the direction rather than continue straight ahead.

**Hard constraints that bound any new plan:**
1. The EU UAV target data is **RGB + NIR only, no elevation** — and has *never been obtained*.
2. The cluster (8× RTX A4000 16 GB, driver 535 / CUDA 12.2, Python 3.11) **cannot run SAM 3**
   without an environment upgrade (needs Python ≥ 3.12, CUDA ≥ 12.6).
3. ISPRS Potsdam was flown **leaf-off**, so it cannot test an NDVI hypothesis at all.

---

## 1. Where everything lives

```
~/Workspace/  (local machine)
├── SRP/                      Phase 1 ViRefSAM. Has SRP_MASTER_SUMMARY.md + CLAUDE.md.
├── SRP II.zip/               Phase 2 ViRefSAM. A DIRECTORY, not an archive.
├── srp-sam3-flair/           Phase 3+. THE CURRENT REPO. git, 5 commits, NOT pushed.
├── LoveDA/                   Track A benchmarks + all the SAM 2 work + checkpoints.
└── SRP_documents/            Proposals, slide decks, study notes, CBST checkpoint.

~/Downloads/
├── SRP-3RD EXPERIMET/        Where Phase 3 was actually run. Merged into the repo,
│                             EXCEPT PROJECT_DEFENSE_REPORT.md (52 KB) which is only there.
└── 2nd iteration - SRP.zip/  Duplicate of SRP II.
```

**Not on disk anywhere:** the EU UAV data, ISPRS Potsdam data, SAM 3 weights, any ViRefSAM
`.pth` checkpoint. The only model weights present are `LoveDA/sam2_checkpoints/sam2.1_hiera_small.pt`
and `LoveDA/log/sam2_finetune*/`.

---

## 2. Every number measured, with its source

### Track A — LoveDA (supervised, 7 classes). Never few-shot.

| Experiment | mIoU | Source |
|---|---|---|
| HRNet-W32 supervised | 0.5134 | `SRP_documents/SRP Research.pdf` p2 (OA 0.6923, κ 0.5809) |
| DeepLabv2 + CBST (UDA) | 0.3509 | same (OA 0.5141, κ 0.3781) |
| SAM 2 **zero-shot oracle** | 0.8467 | same p4 — **uses ground truth to label regions; a ceiling, not a model** |
| SAM 2 fine-tune Phase 1 | 0.4862 best (ep 14), 0.4746 (ep 20) | `LoveDA/log/sam2_finetune/` |
| SAM 2 fine-tune Phase 2 | 0.4923 (ep 2, only checkpoint saved) | `LoveDA/log/sam2_finetune_p2/` |

Phase 1 curve: 0.4401 → 0.4703 → 0.4634 → 0.4552 → 0.4466 → 0.4684 → **0.4862** → 0.4771 →
0.4696 → 0.4746. Peaks at epoch 14, drifts down — mild overfitting.

Model: `sam2.1_hiera_small.pt`, 184 MB. Scripts: `LoveDA/sam2_{zeroshot,finetune,finetune_phase2}.py`.

> **Four different HRNet numbers circulate in the documents**: 0.5134 (measured), 0.58
> (speaker script), 0.35 (deck slide 11 — a copy-paste of the UDA figure), 0.4979 (the
> published LoveDA paper). Pick one and state its split.

### Track B — ViRefSAM on ISPRS Potsdam (base: impervious/building/car, novel: low-veg/tree)

| Phase | Best novel-class val mIoU | Notes |
|---|---|---|
| Phase 1 (`SRP/`) | 0.0709 | **Not a real measurement** — see §4.2 |
| Phase 2 (`SRP II.zip/`) | 0.0560 (ep 450 of 2000) | Leak-free, seed-fixed, 200 episodes |

### Phase 3 — FLAIR, frozen SAM 1 + PerSAM prompting, 1-shot, zero training

| Composite | mIoU | FB-IoU | Vegetation classes | Built / bare classes |
|---|---|---|---|---|
| **rgb** | **0.2860** | 0.2935 | 0.3484 | **0.2267** |
| cir | 0.2535 | 0.2525 | 0.3473 | 0.1595 |
| ndvi_dsm_h | 0.2442 | 0.2748 | 0.3373 | 0.1455 |

Per class (rgb / cir / ndvi_dsm_h): vineyard 0.570/0.587/0.541 · coniferous 0.449/0.444/0.366 ·
plowed 0.374/0.246/0.229 · deciduous 0.345/0.328/0.349 · impervious 0.340/0.124/0.156 ·
water 0.304/0.263/0.262 · herbaceous 0.254/0.253/0.261 · agricultural 0.253/0.244/0.255 ·
bare_soil 0.210/0.155/0.158 · pervious 0.106/0.155/0.082 · brushwood 0.125/0.126/**0.169** ·
building 0.104/0.117/0.104.

Raw files: `outputs/phase3/results_*.json` (tracked in git).

**The reading that matters:** on vegetation the three composites are **tied**. RGB's overall
win comes entirely from albedo-defined classes — impervious 0.340 → 0.124, plowed 0.374 →
0.229. So input substitution does not "use NIR", it *trades away* the colour priors the
encoder was pretrained on, and the trade is bad.

**Caveats on these numbers, all significant:**
- n = 30 episodes/class → per-class SE ≈ 0.024. Per-class gaps under ~0.05 are noise.
  The vegetation "tie" is definitively noise; the built-class gap is real.
- **No domain holdout.** `--holdout_domains` and `--fold` both defaulted to `None`, so
  support and query can come from the same FLAIR domains. Inflates everything.
- **Toy subset only** (~750 MB). Class index has 14 classes, several nearly empty
  (class 13: 5 patches, class 15: 6, bare_soil: 24). Rare-class numbers are unreliable.
- **The prompt-selection strategy was never ablated.** All three runs used
  `strategy="ecological"` with no random/largest/compact control — the contribution is
  unmeasured.
- **It was SAM 1, not SAM 3** — see §4.1.

---

## 3. What the code does now

`srp-sam3-flair/`, git, 5 commits, **not pushed** (GitHub auth failed; remote is set to
`https://github.com/priyeshshrestha/srp-sam3.git`, repo exists and is empty).

| File | Role |
|---|---|
| `datasets/flair.py` | FLAIR loader. 6 composites, domain splits, class index. |
| `ecological/indices.py` | NDVI + local Shannon entropy. **Border bug fixed** (§4.5). |
| `models/canvas.py` | FSS-SAM3 canvas geometry, verified against the released code. |
| `models/prompting.py` | Ecological box selection for "stuff" classes + candidate re-scoring. |
| `models/spectral.py` | **Post-encoder** spectral insertion (plausibility, modulation, fusion). |
| `scripts/evaluate_sam3.py` | Multi-backend evaluator: sam3-native / hf / sam2 / sam1 / mock. |
| `scripts/visualize_flair_predictions.py` | 6-panel qualitative figures. |
| `scripts/inspect_flair.py` | Verifies the band-order assumption empirically. |
| `run.sh` | SLURM sweep: encoders × composites × insertions × strategies. |
| `tests/` | 20 tests, all passing, **no GPU / no data / no model required**. |

### Design decisions worth preserving

- **Composites are the experimental knob.** A frozen RGB model has 3 input slots; which 3
  signals occupy them is the question. Elevation-free: `rgb`, `cir`, `ndvi_h_nir`, `rgb_ndvi`.
- **Post-encoder insertion has a guaranteed floor.** `modulate_similarity(w=0)` and
  `fuse_similarity(alpha=1)` reproduce the RGB baseline *exactly*. Input substitution has no
  such setting, which is why it could only trade.
- **Backend must be explicit.** The silent fallback to `mock` was removed; results record
  `backend`, `model_id`, `uses_elevation`, `transfers_to_rgb_nir`.
- **Split by domain, never randomly.** FLAIR domains vary by department *and* acquisition
  date, so holding them out tests geographic and seasonal transfer.

---

## 4. Findings — things that are settled

### 4.1 Phase 3 ran on SAM 1, not SAM 3

`--model_backend auto` had a silent chain: sam3-native → HF sam3 → segment_anything → mock.
SAM 3 failed (gated weights + Python/CUDA too old), so it loaded
`sam_vit_b_01ec64.pth` from the old ViRefSAM work. The method is **PerSAM-style**: pool a
prototype, cosine-match against query features, take the similarity peak/trough as
positive/negative point prompts, feed to SAM 1's decoder. The canvas code was never called.

The Phase 3 report's *prose* is honest about this (§291, §536), but the directory is
`srp-sam3-flair`, the script is `evaluate_sam3.py`, and the milestone line says "Phase 3
Ecological Foundation Model Architecture". **Rename to what it is before anyone reads it.**

### 4.2 The Phase 1 → Phase 2 "regression" is not real

0.0709 was recorded at **episode 20 of 500** — a randomly-initialised MLP with γ ≈ 0. The
validation pool was 4 tiles, and simulating the actual sampler gives a **76.3% support/query
leak** with only 4 distinct possible queries, so "50 episodes" has effective n ≈ 4. Both
figures are a max over checkpoints (upward-biased). Simulated under the null of *identical*
true means, the expected apparent drop is **+0.0855**; observed was +0.0149. The artefact
model over-predicts by 5.7×. **Phase 2 may well be better.**

Also: 52% of Phase 2 validation episodes have GT below 1% of the patch (the sampler admits a
class at ≥50 of 262,144 px). Holding the model fixed and changing only that prevalence moves
mIoU by 4.7×. Both absolute numbers are largely statements about the metric.

### 4.3 The "51.64% IoU breakthrough" was degenerate

Measured directly from `SRP II.zip/outputs/phase2/qualitative_low_vegetation_1.png`: the GT
panel contains **exactly one unique pixel value**. The sampler only draws patches with ≥50 px
of the class, so the mask cannot be all-background — the entire query is low vegetation. The
prediction covers ~46% of the frame, so IoU ≈ coverage. A predict-everything baseline scores
1.00. **Never cite this figure.**

### 4.4 ViRefSAM is an existing paper

**Bi et al., arXiv 2507.02294, 3 July 2025** — "ViRefSAM: Visual Reference-Guided Segment
Anything Model for Remote Sensing Segmentation". Authors: Hanbo Bi, Yulong Xu, Ya Li,
Yongqiang Mao, Boyuan Tong, Chongyang Li, Chunbo Lang, Wenhui Diao, Hongqi Wang, Yingchao
Feng, Xian Sun. Reports **53.06 mIoU 1-shot on iSAID-5i**.

The project's code uses the paper's exact component names — `VisualContextualPromptEncoder`
("Visual Contextual Prompt Encoder") and `EcologicalAdapter`, whose docstring reads "Dynamic
Target Alignment Adapter" (the paper's second named component). This is a reimplementation,
not a coincidence. Evaluated on iSAID-5i, LoveDA-2i, COCO-20i.

Three divergences from the paper, each mapping to an observed symptom: the paper uses **many
Voronoi-tessellated local background prototypes** (project: one global inverse-pooled
vector); **64 learnable queries with mask-constrained attention to the query image**
(project: 4 static tokens with *no* query-image interaction); and the adapter sits **inside**
the image encoder (project: after it).

**Unresolved:** whether this was a deliberate uncited reimplementation or a name collision.
Must be settled before the write-up.

### 4.5 A Shannon entropy bug, inherited from the original code

`compute_shannon_entropy_torch` convolved with **zero padding**, so windows at the patch edge
saw phantom pixels belonging to no bin; probabilities stopped summing to 1 and the entropy
formula read the deficit as diversity. On a *uniform* raster the interior correctly returns
~9e-6 but **every border pixel returns ≈ 0.13** — a ring of fabricated heterogeneity of width
`kernel_size // 2`, scaling with window size (~2% of a 512 px patch at 7 px, ~8% at 21 px).

**Fixed in `srp-sam3-flair`** (replicate padding; `padding_mode="zeros"` retained for
reproducing old numbers). **Still live in `SRP/` and `SRP II.zip/`**, and it has affected
every Shannon map they produced.

### 4.6 Trainable-parameter counts in both ViRefSAM reports are wrong

Actual: **402,113** (Phase 1) and **467,649** (Phase 2) — ≈0.50% of the ~94M model, not the
"~263K, <0.3%" both reports state. `train_virefsam.py` prints the true count at startup, so
the run logs contradict the reports.

### 4.7 Two structural defects in the ViRefSAM prompt pathway

- The 4 prompt tokens are concatenated onto an **empty** sparse embedding, but in SAM v1
  every sparse prompt is `PositionalEncodingRandom(coords) + point_embeddings[label]`. The
  tokens carry **zero positional content**, while `TwoWayTransformer` adds `image_pe` to the
  keys and expects positionally-anchored queries. Large, low-frequency, blobby output is the
  direct predicted consequence — and it was present in Phase 1 too.
- A final `LayerNorm` renormalises every episode's tokens, **erasing the prototype's
  magnitude**. Only direction survives, in a space the frozen decoder never saw.

Switching to PerSAM-style *point* prompts (which SAM's decoder was designed for) took mIoU
from 0.056 to 0.286. The diagnosis was correct and the fix worked.

### 4.8 Two hypotheses tested adversarially and REFUTED

- **"The background prototype acts as a negative prompt causing collapse"** — REFUTED.
  `p_bg` is 256 extra input features to a trainable `Linear`, not a labelled token consumed
  by a pretrained suppression operator. `W_bg = 0` exactly recovers Phase 1 and is where
  weight decay pushes. And the symptom is backwards: documented collapse is to **empty**
  masks (mIoU falls 21.9 while FB-IoU falls only 10.5 — the signature of shrinking, not
  inverting), whereas the project's predictions cover 45–58%.
- **"Feed a CIR composite for free NIR"** — POOR, and subsequently confirmed by measurement.

---

## 5. The literature position — be blunt about this

| Original novelty claim | Status |
|---|---|
| SAM + few-shot segmentation | **Closed.** ViRefSAM (2507.02294), SEMPNet (GIScience & RS, Dec 2024), FSS-SAM3 (2604.05433), plus a 2026 survey of the subfield (MDPI Remote Sensing 18(4):637). |
| SAM + NDVI / ecological channels | **Closed.** VegSAM (CVPRW 2026) injects NDVI priors into SAM's encoder via adapter + LoRA. GMBFormer is NDVI-guided. |
| Multi-country UAV evaluation | **Substantially eroded.** ProC-SAM3 reports on UAVid 60.0, UDD5 73.4, VDD 67.5. |
| **Local Shannon entropy as an INPUT prior** | **Genuinely open.** Every ecological work found computes Shannon/Simpson/Pielou as an *output* metric derived from segmentation results. Using it as an input is an inversion with no precedent found. Narrow but real, and the project under-argues it. |

**Also on record:** ProC-SAM3 reports **64.5 mIoU on ISPRS Potsdam with no training at all**.
Different protocol (open-vocabulary all-class vs base/novel few-shot), but state the
difference plainly rather than letting someone else find it.

### Key papers

- **ViRefSAM** — Bi et al., arXiv 2507.02294 (the name collision)
- **FSS-SAM3** — Tsai, Lin & Wang, arXiv 2604.05433, 7 Apr 2026. Training-free FSS from a
  frozen SAM 3 via spatial concatenation. SOTA on PASCAL-5ⁱ (79.6) and COCO-20ⁱ (66.6).
  Code: `github.com/WongKinYiu/FSS-SAM3`. PDF cached at
  `~/.claude/projects/.../tool-results/webfetch-1790617705255-vcokn3.pdf`
- **SAM 3** — arXiv 2511.16719, released 19 Nov 2025
- **VegSAM** — CVPRW 2026 (closes the SAM + NDVI leg)
- **Sherrah 2016** — arXiv 1606.02585. RGB vs CIR on ISPRS Potsdam: ImageNet pretraining gave
  **+1.91% with RGB vs +1.13% with CIR** — the closest real evidence on false-colour input.

### Facts about SAM 3 worth keeping

- **Cross-image exemplar prompting is NOT supported.** Exemplar tokens ROI-pool from the
  query image's own feature map. Verified three ways including the released code. *This is
  why the canvas trick exists* — it's a necessity, not a shortcut.
- **Text carries most of the performance.** FSS-SAM3 Table 5, COCO 1-shot: text-only **74.9**,
  visual-exemplar-only **66.6**, both **75.8**. The box adds +0.9 over text.
- **Negatives are catastrophic**: 66.6 → 54.8 (one negative, −11.8) → 44.7 (≤5). The authors
  disabled them.
- **It is instance/box based with no mechanism for "stuff" classes.** The support *mask* is
  never shown to the model — only a box around one representative instance. For land cover
  the semantic-mask bbox is often the whole tile. `models/prompting.py` fills this gap.
- **Licence:** SAM License (not Apache). Academic + commercial use permitted, but §1b(ii)
  makes **acknowledgement in any publication mandatory**, and derived weights must ship the
  licence.
- Checkpoint 3.45 GB, ~0.9B params, native resolution 1008×1008. SAM 3.1 is a *video*
  release — no image benchmark table at all; use `sam3.pt` for images.

---

## 6. Hard constraints

### The EU UAV target data
**RGB + NIR, no elevation.** And it has **never been obtained** — six months in, `eu_uav.py`
has never been run against a single file. This is the single biggest project risk and the
only blocker that costs *calendar* time rather than compute. Ask Ahmad, repeatedly.

Worth asking: if the campaigns flew with forward/side overlap, a photogrammetric DSM may be
derivable via Structure-from-Motion even though the delivered product is RGB+NIR
orthomosaics. Not assumed anywhere in the code.

### The cluster
The university GPU server (address kept out of the repo). 8× RTX A4000 16 GB. Driver 535.171.04 → **CUDA 12.2**.
**Python 3.11.16.** 251 GB RAM. **No `module` command** — a plain conda box; SLURM presence
unconfirmed (`run.sh` assumes `sbatch`; check `sinfo`). GPUs 1, 2, 6, 7 were in use by others
— it is shared, so pin `CUDA_VISIBLE_DEVICES`.

**SAM 3 needs Python ≥ 3.12 and CUDA ≥ 12.6.** Python is fixable with a conda env; the CUDA
driver is the real blocker (minor-version compatibility *may* carry a cu128 PyTorch wheel on
a 12.2 driver, untested). SAM 2 and SAM 1 have no such problem.

### Datasets
- **ISPRS Potsdam** — flown **leaf-off**. Tree NDVI μ ≈ 0.207, overlapping bare soil. Cannot
  test an NDVI hypothesis; the ablation is answered by the data, not the method. Also only 2
  novel classes, and a pathological base→novel split (rigid man-made → organic).
- **FLAIR** (IGN) — 0.2 m, **B, G, R, NIR, Elevation** (BGR-first; NIR at index **3**), masks
  1–19 with **no class 0**, 55 domains varying by geography *and season*. Licence: Open
  Licence 2.0 / etalab-2.0, attribution only. Toy subset ~750 MB; FLAIR-HUB full is ~750 GB.
- **LoveDA** — already downloaded, 7 classes, but **RGB only, no NIR**. Cannot carry NDVI.

---

## 7. Open questions for the rethink

1. **What is the contribution?** Shannon-as-input-prior is the only surviving leg. Is it
   enough, or does the project need reframing? One candidate that the evidence supports:
   *"Where should spectral information enter a frozen foundation model?"* — a systematic
   study across insertion points (input substitution / similarity modulation / prompt
   selection / candidate re-scoring / dual-stream) and encoders (SAM 1 / 2 / 3). You already
   have a clean negative result for input substitution to anchor it.
2. **Which encoder?** SAM 1 produced 0.286 and is the *weakest* candidate. SAM 2 Hiera-S is
   multi-scale, already downloaded, Apache-2.0, and runs on the current environment. SAM 3 is
   blocked on an environment upgrade. **SAM 2 is untested on the few-shot task and may simply
   win.**
3. **Which dataset is the deliverable?** FLAIR is here and works. EU UAV is the nominal
   target and does not exist on disk. Potsdam cannot test the hypothesis. This is Ahmad's
   call, not the team's.
4. **How is the ViRefSAM name collision handled** in the write-up?
5. **Is "training-free" the right frame?** It is honest, cheap, and gives enormous ablation
   throughput (cache SAM's candidate sets once, sweep ecological rules offline in seconds).
   But it caps the ceiling at what a frozen model can do.

---

## 8. Immediate actions, independent of the rethink

1. **Email Ahmad about the EU UAV data.** Costs calendar time; nothing else unblocks it.
2. **Read arXiv 2507.02294** and settle the ViRefSAM provenance question.
3. **Push the repo.** GitHub auth is failing — no valid token in the keychain, and none of
   the three SSH keys authenticate. Fix with `gh auth login`, a PAT, or by adding
   `~/.ssh/id_ed25519.pub` to GitHub. 5 commits are waiting.
4. **Run the SAM 2 backend** — it is wired and needs no new environment.
5. **Fix the Shannon border bug in `SRP/` and `SRP II.zip/`** if any of their numbers will be
   reported.
6. **Change the cluster password** — one was shared in a chat transcript. (The commit that contained it was removed from git history before the first push.)

---

## 9. Calibration — things I got wrong in the last session

Recorded so the next session weights my confidence appropriately.

- Hypothesised the background prototype was acting as a negative prompt causing Tsai-style
  collapse. **Wrong on mechanism and on symptom.** The symptom was backwards — documented
  collapse is to empty masks, the project's predictions cover 45–58%.
- Recommended the CIR composite as a cheap way to exploit NIR. **Measured worse than RGB.**
- Recommended `shannon_source="elevation"` as strictly better. **It cannot transfer** —
  the EU UAV payload has no DSM.
- Scoped the new repo as SAM-3-only and did not carry SAM 2 forward as a backend, despite
  having read the LoveDA logs and knowing SAM 2 was the project's best-performing model.
- Treated the 0.0709 → 0.0560 drop as real and worth explaining. **There is no drop** — the
  Phase 1 number was measurement noise.

The pattern: mechanistic stories built on small deltas were wrong; **direct measurement and
adversarial checking were right.** Prefer cheap experiments over plausible narratives.
