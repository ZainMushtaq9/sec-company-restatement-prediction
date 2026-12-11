# Project 65 — SEC Fundamentals: Classifying Material Restatements in SEC Filings

**Delivery folder:** `~/workspace/master-research-audit/Project_65_SEC_Fundamentals/Alg/`
**Audit:** Master Research Audit, Project 65 (Scope A — Kaggle 58–65). Phases 1–12 + 22 complete; this folder is the Phases 13/14/15 delivery (final structure, quality control, packaging).
**Author:** Muhammad Zain Mushtaq
**Dataset:** SEC Company Fundamentals, Ratios & Restatements — Kaggle `darkmatternet/sec-company-fundamentals-ratios-restatements` (16,918 US registrants in the reference file; 230,187 annual filings; 934,309 restatement signals; fiscal periods 2009–2026; seven files). Modelled set: 138,673 company-years, 2009–2025, covering 15,006 companies. Time split: train/val/test with test n = 20,787 (2023–2025). Modelled positive rate 0.3567 (49,471 / 138,673); exploratory rate 0.2074 (47,732 / 230,187).

## Headline results

**Final notebook (delivered run, 8 Dec 2026 — verified, primary):**

- **XGBoost, test accuracy 0.7921** (n=20,787), Wilson 95% CI [0.7865, 0.7975]
- **ROC-AUC 0.8500, F1 0.7264** (precision 0.7211, recall 0.7317); **val accuracy 0.7672 / F1 0.6406**; CV ROC-AUC 0.8308 (prefit-prep folds 0.8426 / 0.8326 / 0.8172)
- **Confusion matrix [[10,729, 2,219], [2,103, 5,736]]** — the model catches 99.2% of repeat restaters and misses 84.5% of first-time restaters.
- Baselines: majority class 0.6229; the one-feature rest-prev1-only rule scores **0.7953 accuracy** (above the full model, McNemar p = 0.076, not significant) — the model's edge is ranking (AUC 0.8500 vs 0.7744) and F1, not accuracy.
- Demo (first three test rows): **3 / 3 correct** (P = 0.0555 / 0.4803 / 0.7020, Wilson [0.44, 1.00]).

**Qualifications (read before quoting any headline):** the published 0.8627 / 0.9438 XGBoost headline is **disclosed as inflated** — same-period signal features leak the target (P(restated=1 | sig_rows>0) = 0.6101 vs 0.0000; 100% of positives have sig_rows>0) and no PIT filter can fix it (98.13% keep share). 0.8627 is never presented as the honest result anywhere in this folder. The headline was selected on the test set with no validation split in the original project (winner's-curse bound 0.0000 accuracy / 0.00002 F1); the Phase 12 validation redesign (S1) fixes the procedure going forward but its crown does **not** transfer to the locked test as a headline — S1 crowns LightGBM by selection F1 (0.6556 vs XGBoost 0.6545, a near-tie), its primary headline is the strict-PIT XGBoost refit (accuracy 0.6792, ROC-AUC 0.8031, F1 0.6536), and the final-status LightGBM refit (0.7875 / 0.8489 / 0.7238) is an upper bound only. The drop-ratios gain (0.8015, McNemar p = 1.3e-12) does **not** replicate under validation-based selection (selection-set F1 0.6477 vs full 0.6550) — neither pruned arm was adopted and 0.8015 is retired as a test-measured artefact. **D65-20: the "recomputed ratios" are not ratios** — `safe_div` returns its numerator and never divides (verified by exact equality on all 138,673 rows), so the 14 "ratio" features are gated-numerator (dollar-level) features and the Beneish GMI/LVGI/TATA components built from them inherit the scaling caveat; all model numbers are for the as-built features and a re-run on true ratios is future work. Calibration is poor (ECE-10 0.1087; a quoted "70% chance" is really ~61%; isotonic recalibration gives Brier 0.1480, ECE-10 0.0450). First-time restaters: recall 0.155, below the majority baseline on those rows; 2,060/2,103 misses (98.0%) are first-time. Held-out-company test rows score 0.8119 — no collapse on unseen companies. Partial Beneish ROC-AUC 0.3987 / Dechow 0.4901 reproduce 65-A exactly. This is a leakage-audited benchmark-methods contribution — **a restatement sorter over already-filed disclosures, not fraud detection, misstatement detection, an audit/screening tool, investment advice, or evidence about returns** — no market data exists on disk, so no returns sentence is supportable. The "first classifier built on this dataset (published November 2026)" claim is qualified as "first as far as search can establish": the Kaggle Code tab was not opened live.

## Licence — READ BEFORE SUBMISSION

The dataset licence is **NOT STATED anywhere** — the Kaggle page Licence section is empty and no licence statement exists in any retrieved source (re-checked 8 Dec 2026, Phase 12). The "U.S. Government Works" assertion from 65-A is explicitly **not** repeated as fact. **The paper is NOT SUBMITTED** (stated in the front matter, reading note, licence note and footer of both paper outputs). Target venue: *Expert Systems with Applications* (Elsevier — published the direct precedent on this exact task, Dutta, Dutta & Raahemi 2017, *Expert Syst. Appl.* 90, 374–393); fallback: *EPJ Data Science* (Mazzarisi et al. 2024, *EPJ Data Sci* 13:66); stretch: *The Journal of Finance and Data Science* — only after the 8-K validation arm exists. Framed as a leakage-audited benchmark-methods paper, NOT a fraud-detection or audit-tool paper.

## Erratum — REPORT-corrected.md §11 (read before citing from it)

`REPORT-corrected.md` §11, line 436, attributes DOI **10.1145/3490354.3494453** to "Karakatsanis, Chalkiadakis & Tsapatsoulis, Financial fraud detection using machine learning on imbalanced data". **That attribution is wrong.** The DOI belongs to **Zavitsanos et al. 2021, "Financial misstatement detection: a realistic evaluation", ICAIF'21** (Phase 4 listing, confirmed by web search in Phase 22). The Phase 22 paper in this folder carries the correct citation; only the Phase 12 corrected-report record carries the error. The delivered copy of `REPORT-corrected.md` was deliberately **not** edited (it is the Phase 12 record, byte-identical to its source) — use the paper's citation for that DOI, not the report's §11 line.

## What is in this folder

| File | What it is |
|---|---|
| `65-final.ipynb` | **The EXECUTED final notebook** (1,067,745 B): 50 code cells, 0 markdown, 0 comments, 0 docstrings; exec 1–50 sequential, 0 errors, 12 inline PNGs; delivered run 563.3 s (Phase 12). One stderr output (cell 37, a tqdm IProgress library warning — not an error; see `Verification_Checklist.md` §1). |
| `Project_Final_Report.docx` | Final research paper, DOCX (1,688,749 B): 17,756 words, 14 sections, 26 tables, 10 figures, 23 references. |
| `Project_Final_Report.pdf` | Same paper, PDF (2,066,104 B, 47 pages, A4). DOCX and PDF were built from one content model, so they cannot drift; Phase 22 cross-check PASS, 0 numeric mismatches over 858 key numbers; this phase's 34-number spot-check also 0 deltas (see `Verification_Checklist.md` §1). |
| `REPORT-corrected.md` | The Phase 12 corrected report (78,857 B, 11,929 words) — the paper's source text. Byte-identical to `working/65/final/REPORT-corrected.md`; 0 placeholders. See the erratum note above for its §11 DOI error. |
| `results_summary.csv` | Consolidated results table (2,010 B, 12 data rows + header) with a provenance column labelling every row, Wilson columns and a `selected_by_validation` flag. Shipped here per the Phase 13/14/15 task — unlike Projects 58–62, which did not ship their consolidated CSV. |
| `figures/` | The 10 figures (fig01–fig10, PNG, 300 dpi), byte-identical to the Phase 12 verified figures. |
| `phase2_dataset_audit.md` | Phase 2 — dataset authenticity & quality audit (verdict FAIL — CRITICAL LEAK: P=0.6101 vs 0.0000; licence not stated anywhere; 11 issues: Critical 1, Major 3, Minor 3, Info 4). |
| `phase3_code_audit.md` | Phase 3 — notebook code audit (verdict NEEDS CORRECTION; original re-executed cleanly, leaking headline 0.8627/0.9438 reproduced exactly; corrected notebook executed, cleaned headline 0.7921/0.8500; 14 issues: Critical 1, Major 1, Minor 6, Info 6). |
| `phase4_novelty.md` | Phase 4 — research gap & novelty (20 sources surveyed, all DOIs/URLs verified by search; novelty NARROWED — "first ML model on restatements" FALSE, "first time-based split" FALSE; surviving novelty is the leak measurement + strict-PIT bound + cleaned benchmark; 22 banned claims; 11 open items). |
| `phase5_6_model_validation.md` | Phases 5+6 — model & technology audit + training/validation verification (8-check tally 4 PASS / 1 qualified PASS / 2 PARTIAL / 1 FAIL — selection by test, no validation split; independent refit reproduces the corrected run exactly, max abs delta 0.0000 on all 48 metric values; 13 issues: 0 critical, 5 major, 8 minor). |
| `phase7_8_graphs_consistency.md` | Phases 7+8 — graph audit + report/notebook consistency audit (published figures PASS 2 / FAIL 0 on arithmetic but depict the pre-correction leaking run; 8 figures missing; Phase 8: 2 Critical, 4 Major, 12 Minor — 18 total). |
| `phase9_10_domain_robustness.md` | Phases 9+10 — domain review + statistical robustness (history-driven sorter that cannot see first-time restaters; 0.8015 ablation gain, McNemar p = 1.3e-12; calibration ECE 0.1087; strict-PIT floor 0.6757; 28 verbatim overreaching sentences with corrected wording; validation design §15; 20 issues: 0 critical, 7 major, 9 minor, 4 info). |
| `phase11_reviewer_simulation.md` | Phase 11 — three simulated reviewers (R1 Major Revision; R2 Major Revision conditional on the §15 redesign being executed; R3 Reject as a fraud/misstatement-detection or audit-tool paper / Major Revision as a leakage-audited benchmark-methods paper) + consolidated Major Revision decision and 33 items (MUST-FIX 12 / SHOULD-FIX 9 / NICE-TO-HAVE 6 / CANNOT-FIX 6). |
| `phase12_verification_log.md` | Phase 12 — verification log for the final notebook, figures and corrected report (MUST-FIX 12/12 DONE; SHOULD-FIX 8/9 DONE, 1 PARTIAL — S7 search-only; NICE-TO-HAVE 0/6; CANNOT-FIX 6/6 disclosed; D65-20; originals 6/6 md5 OK). |
| `build_log.md` | Phase 13 — this delivery's build record (what was copied, from where, with byte-identity hashes). |
| `verification_log.md` | Phase 14 — this delivery's QC record (summary; the full per-deliverable record is `Verification_Checklist.md`). |
| `Verification_Checklist.md` | Phase 14 — full quality-control record (per-deliverable PASS/FAIL with measured values). |
| `README.md` | This file — delivery index. |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself. Verify with `sha256sum -c SHA256SUMS.txt` from inside this folder. |

**Deliverable filenames:** this folder ships `Project_Final_Report.docx` / `.pdf` — the same names as Projects 58/59/60/62/63/64. The names were **kept as built** (they match the delivery pattern and the Phase 22 build outputs); no rename was made.

**Figures folder name:** the figures live in `figures/` (the name in the Phase 13/14/15 task and in `working/65/final/`), not `graphs/` (the 58–64 delivery-pattern name) — the PNGs are byte-identical to `working/65/final/figures/`.

**Not shipped:** the pre-execution clean notebook (`65-final.pre-exec.ipynb`, 115,807 B) and the archived run artefacts (`exec_log.txt`, `exec_start_epoch.txt`, `exec_end_epoch.txt`, `cell_outputs.txt`, `phase22_crosscheck.md`, `crosscheck65.py`, `build_paper65.py`, `build_final.py`, `execute_final.py`, `Project_Final_Report.html`, `pre_run_md5.txt`, `post_run_md5.txt`) remain in `working/65/final/` and `working/65/`, unedited. Nothing was excluded for carrying a wrong number (see `Verification_Checklist.md` §4 — the sweep found none in the shipped set).

## How to reproduce

1. Original data and notebooks are under `~/workspace/kaggle-original/65-sec-fundamentals/` (never modified; pre/post-run md5 of 6 files identical — see `phase12_verification_log.md` §12).
2. Open `65-final.ipynb` and run all cells in a clean kernel (`~/workspace/venv_nb/bin/python`: Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, SHAP 0.54.1, scipy 1.18.1; ~9 min on the audit machine — delivered run 563.3 s). The notebook reads the original data read-only and writes only into its own run directory.
3. The paper is generated from `working/65/build_paper65.py` (python-docx + WeasyPrint 70.0) from `REPORT-corrected.md` + the Phase 12 log; the DOCX/PDF in this folder are the Phase 22 outputs, not re-rendered here.

## How to verify this delivery

```bash
cd ~/workspace/master-research-audit/Project_65_SEC_Fundamentals/Alg
sha256sum -c SHA256SUMS.txt   # every file must report OK
```

`Verification_Checklist.md` records the full QC: notebook cell/comment/docstring/execution counts, DOCX/PDF section and caption counts, key-number counts identical in DOCX and PDF, all 10 figures at 300 dpi and byte-identical to the Phase 12 verified figures, and md5 byte-identity of every copied file against its source.

## Status

Proposed Section 18 label: **VERIFIED WITH LIMITATIONS** (proposal only — the coordinator/parent confirms the final label). See `Verification_Checklist.md` §6 for the justification. Nothing in this folder has been submitted to, or modified on, Kaggle or GitHub.
