# Deliverables (built snapshots)

Copies of the documents built into the git-ignored `presentation/out/`, kept here so they can be read on GitHub
without rebuilding. Each file reflects the results at the time it was built; the sources are in `docs/` and
`presentation/`.

| File | What | Source |
|---|---|---|
| **`Group7_Final_Results_NIR.pdf`** | **Final results (29 Nov 2026): SAM 3 RGB vs RGB+NIR vs NDVI adapter vs visible-index control, 3 seeds each, plus IGN's models, all on the full official test set. Start here.** | `docs/final_results.md`, `docs/final_figures.py` |
| `SRP_Group7_Final.pptx` | Final presentation deck (student IDs removed from the title slide) | `presentation/build_deck.py` |
| `SRP_Group7_Speaker_Script.pdf` | Speaker script for the deck | `presentation/speaker_script.md` |
| `Group7_Project_Status.pdf` | Project status | `docs/group_update.md` |
| `Group7_Technical_Report_NIR.pdf` | Technical report: SAM 3 RGB vs RGB+NIR training | `docs/technical_nir_training.md` |
| `Group7_Model_Explained.pdf` | How the fine-tuned SAM 3 model works (layers, LoRA, NIR input, semantic head) | `docs/model_explained.md` |
| `Group7_NIR_Update_2026-11-27.pdf` | NIR update of 27 Nov 2026 (IGN reference, radiometry, fast NDVI-adapter batch) | `docs/update_2026-11-27.md` |

Note: the 27 Nov update reports the short "fast" batch (2,000 steps, priority-class focus, 2,000 test images).
Several of its findings were not confirmed by the full runs; it now opens with a correction box, and section 7 of
the final results lists every change. The deck (`SRP_Group7_Final.pptx`) predates the final results.

The repository is public: never add a file here that contains student IDs, hostnames, IPs or local paths.
