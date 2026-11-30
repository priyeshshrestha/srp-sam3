# Deliverables (built snapshots)

Copies of the documents built into the git-ignored `presentation/out/`, kept here so they can be read on GitHub
without rebuilding. Each file reflects the results at the time it was built; the sources are in `docs/` and
`presentation/`.

| File | What | Source |
|---|---|---|
| **`Group7_Complete_Report.pdf`** | **The complete report (29 Nov 2026). Start here.** Goals and every decision; the 4 trained arms x 3 seeds and IGN's models on the full official test set; training-loss curves; Shannon diversity from the maps; the training-free few-shot benchmark; NDVI masks and radiometry; the EU drone data and how to label it; **ISPRS Potsdam zero-shot and few-shot fine-tuning (section 15, updated 30 Nov incl. plain SAM 3 with 1 piece)** | `docs/complete_report.md`, `docs/final_figures.py`, `docs/loss_figures.py`, `docs/potsdam_figures.py` |
| `SRP_Group7_Final.pptx` | Final presentation deck, 24 slides: few-shot benchmark, NIR training (4 arms + IGN), ISPRS Potsdam (built with `--public`: no student IDs) | `presentation/build_deck.py` |
| `SRP_Group7_Poster_A1.drawio` | A1 poster (print size), editable in draw.io (font Georgia; charts and photos embedded as images) | `presentation/build_poster.py` (default `--paper A1`) |
| `SRP_Group7_Poster_A3.drawio` | The same poster at A3 | `presentation/build_poster.py --paper A3` |
| `SRP_Group7_Speaker_Script.pdf` | Speaker script for the deck | `presentation/speaker_script.md` |
| `Group7_Project_Status.pdf` | Project status | `docs/group_update.md` |
| `Group7_Technical_Report_NIR.pdf` | Technical report: SAM 3 RGB vs RGB+NIR training | `docs/technical_nir_training.md` |
| `Group7_Model_Explained.pdf` | How the fine-tuned SAM 3 model works (layers, LoRA, NIR input, semantic head) | `docs/model_explained.md` |
| `Group7_NIR_Update_2026-11-27.pdf` | NIR update of 27 Nov 2026 (IGN reference, radiometry, fast NDVI-adapter batch) | `docs/update_2026-11-27.md` |

Note: the 27 Nov update reports the short "fast" batch (2,000 steps, priority-class focus, 2,000 test images).
Several of its findings were not confirmed by the full runs; it now opens with a correction box, and section 12 of
the complete report lists every change. The deck (`SRP_Group7_Final.pptx`, 24 slides, rebuilt 30 Nov) includes the final results and Potsdam; build it with
`python presentation/build_deck.py --public --out deliverables/SRP_Group7_Final.pptx`.

The repository is public: never add a file here that contains student IDs, hostnames, IPs or local paths.
