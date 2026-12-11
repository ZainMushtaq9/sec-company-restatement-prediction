# Build Log — Project 65: SEC Fundamentals (Phase 13)

- **Date:** 8 December 2026
- **Worker:** Phases 13/14/15 delivery worker (parent orchestrator 0eb536b7)
- **Delivery folder:** `~/workspace/master-research-audit/Project_65_SEC_Fundamentals/Alg/`
- **Pattern:** mirrors the Projects 58–64 delivery folders (`Project_64_Insider_Trading/Alg/` is the closest template), with the same two deliberate, task-directed differences recorded below (shipped `results_summary.csv`; separate `build_log.md` + `verification_log.md`), plus one further task-directed difference (figures folder named `figures/`, not `graphs/`).

## Sources (nothing rebuilt, nothing edited)

All files below were **copied** (not rebuilt, not re-rendered, not edited) from the verified Phase 12 / Phase 22 sources. The paper DOCX/PDF are the Phase 22 builds, byte-identical to `working/65/final/` — the paper was **not** rebuilt in this phase.

| Delivered file | Source | Size (bytes) | md5 (delivered = source) |
|---|---|---|---|
| `65-final.ipynb` | `working/65/final/65-final.ipynb` | 1,067,745 | `3f553b6f4b18226653ecec0b02180aa0` |
| `Project_Final_Report.docx` | `working/65/final/Project_Final_Report.docx` | 1,688,749 | `e60272674e3c778760d098738bbef132` |
| `Project_Final_Report.pdf` | `working/65/final/Project_Final_Report.pdf` | 2,066,104 | `c02db7585e6c81143e291efd72b7b169` |
| `REPORT-corrected.md` | `working/65/final/REPORT-corrected.md` | 78,857 | `37351c29e733b4667704ccb3332c49b2` |
| `results_summary.csv` | `working/65/final/results_summary.csv` | 2,010 | `07680fa4fdaac00bea5bc42133c23594` |
| `figures/fig01_ratio_correlation_heatmap.png` | `working/65/final/figures/fig01_ratio_correlation_heatmap.png` | 258,438 | `168f9a32e4013eaddc2faa68befaea32` |
| `figures/fig02_feature_importance.png` | `working/65/final/figures/fig02_feature_importance.png` | 220,202 | `5bf496973d4ff8629128ba201c81c1db` |
| `figures/fig03_confusion_matrix.png` | `working/65/final/figures/fig03_confusion_matrix.png` | 117,306 | `a470316fc8b98875c71a4302a4a8a804` |
| `figures/fig04_roc_curves.png` | `working/65/final/figures/fig04_roc_curves.png` | 309,283 | `a186169403f152eebc770b8970479373` |
| `figures/fig05_calibration.png` | `working/65/final/figures/fig05_calibration.png` | 262,723 | `14a6731dd5239327e44c096a7d1b38b0` |
| `figures/fig06_per_year.png` | `working/65/final/figures/fig06_per_year.png` | 157,597 | `09ecc7270104f6e18141b7e5bc2c0c49` |
| `figures/fig07_cv_folds.png` | `working/65/final/figures/fig07_cv_folds.png` | 122,020 | `e6560dbc018654b396520808d0284e2e` |
| `figures/fig08_threshold_sweep.png` | `working/65/final/figures/fig08_threshold_sweep.png` | 197,383 | `8a8e04fca71d092d462cf07b0710b356` |
| `figures/fig09_model_comparison.png` | `working/65/final/figures/fig09_model_comparison.png` | 165,375 | `0bc855f327a41f7fd5877f08d3a355d9` |
| `figures/fig10_ablation.png` | `working/65/final/figures/fig10_ablation.png` | 147,424 | `19b172a69359855f6073280a6dcff4eb` |
| `phase2_dataset_audit.md` | `working/65/phase2_dataset_audit.md` | 23,504 | `fe2aae3002bf8930736cc31bb040b2d4` |
| `phase3_code_audit.md` | `working/65/phase3_code_audit.md` | 26,581 | `362e6395b42347bb5b0e1377e809c677` |
| `phase4_novelty.md` | `working/65/phase4_novelty.md` | 76,063 | `0d18f4f5fa77d69ecd51d9ce99f2a63d` |
| `phase5_6_model_validation.md` | `working/65/phase5_6_model_validation.md` | 47,862 | `64e7bf28f9f32980376120c8d694d63d` |
| `phase7_8_graphs_consistency.md` | `working/65/phase7_8_graphs_consistency.md` | 50,055 | `58c9687c889655ebf808a1d2cf1ca2b3` |
| `phase9_10_domain_robustness.md` | `working/65/phase9_10_domain_robustness.md` | 112,402 | `bab921d63579c5a40d7e420a8f65b990` |
| `phase11_reviewer_simulation.md` | `working/65/phase11_reviewer_simulation.md` | 118,011 | `64b5b1f4339ca051100eb12f08370133` |
| `phase12_verification_log.md` | `working/65/final/phase12_verification_log.md` | 26,763 | `1a8215bfb49e28e1eb8d240c76cd49d3` |

## Files written in this phase (new, not copies)

| File | What it is |
|---|---|
| `README.md` | Delivery index (headlines with qualifications, licence, contents, reproduce/verify instructions, erratum note on REPORT-corrected.md §11). |
| `Verification_Checklist.md` | Phase 14 full QC record (per-deliverable PASS/FAIL with measured values). |
| `build_log.md` | This file. |
| `verification_log.md` | Phase 14 QC summary (points to `Verification_Checklist.md` for the full record). |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in `Alg/` except itself, computed **after** all other files were final. |

## Differences from the 58–64 pattern (deliberate, recorded)

1. **`results_summary.csv` is shipped.** Projects 58–62 did not ship their consolidated results CSV. The Phase 13/14/15 task for Project 65 explicitly names `results_summary.csv` as part of the delivery structure, so it is included (2,010 B, 12 data rows + header, provenance + Wilson columns, `selected_by_validation` flag). Recorded in the README and in `Verification_Checklist.md` §1, deliverable 14 / §4.
2. **`build_log.md` and `verification_log.md` are shipped.** The task names them as part of the delivery structure; Projects 58–62 carried the same information inside `phase12_verification_log.md` and `Verification_Checklist.md`. Both are present here as well, so nothing is lost.
3. **Figures folder is `figures/`** (the name in the Phase 13/14/15 task and in `working/65/final/`), not `graphs/` (the 58–64 delivery-pattern name). The PNGs are byte-identical to `working/65/final/figures/`.

## What was NOT done in this phase

- The final notebook was **not** re-executed (Phase 12 delivered run stands: 563.3 s, 0 errors).
- The paper was **not** rebuilt (Phase 22 builds stand; byte-identical copies).
- `REPORT-corrected.md` was **not** edited in this phase — its §11 DOI error (see the erratum note in `README.md` and `Verification_Checklist.md` §3) is flagged, not silently fixed, because the file is the Phase 12 record.
- No source file under `working/65/` or `~/workspace/kaggle-original/65-sec-fundamentals/` was modified, overwritten, or deleted. Originals re-verified 6/6 md5 OK after this phase's work (see `verification_log.md`).
- Nothing was sent to Kaggle or GitHub.
