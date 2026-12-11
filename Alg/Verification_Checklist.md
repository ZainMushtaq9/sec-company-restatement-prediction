# Verification Checklist — Project 65: SEC Fundamentals

- **Project:** 65 — SEC Fundamentals: Classifying Material Restatements in SEC Filings (Kaggle `darkmatternet/sec-company-fundamentals-ratios-restatements`)
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 8 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_65_SEC_Fundamentals/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/65/final/` (executed final notebook, Phase 22 DOCX/PDF, REPORT-corrected.md, results_summary.csv, phase22_crosscheck.md, figures) and `~/workspace/master-research-audit/working/65/` (phase audit docs, `pre_run_md5.txt`); live project folder `~/workspace/kaggle-original/65-sec-fundamentals/` for the originals check.
- **Method:** every check below was run programmatically against the Alg/ copies on 8 December 2026 (nbformat + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity; `wc -w`/`wc -l` for the report word/line counts, matching the Phase 12 method). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `65-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly |
| Cell count / types | PASS — **50 cells, all code; 0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 50 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS — **1–50 sequential, 0 error outputs**. This is the **executed** copy (the 58/59/60 precedent). |
| stderr outputs | **1 stderr output, not an error** — cell 37 carries a `TqdmWarning: IProgress not found. Please update jupyter and ipywidgets` warning from the tqdm import. It is a library warning emitted during the delivered run, already present in the Phase 12 executed notebook; it changes no number and is not a notebook defect. Recorded here (unlike Project 64, which had 0 stderr outputs) so the count is not misread as a failure. |
| Inline images | PASS — **12 inline PNG images** (10 new figures + 2 base-cell plots) |
| Byte-identical to the Phase 12 final notebook | PASS — md5 `3f553b6f4b18226653ecec0b02180aa0`, identical to `working/65/final/65-final.ipynb`; size 1,067,745 bytes |
| Execution evidence | Phase 12 delivered run: nbclient, exit 0, runtime **563.3 s**, kernel `~/workspace/venv_nb/bin/python` (Python 3.12; xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.9.1, pandas 3.1.1, shap 0.54.1, scipy 1.18.1); `exec_log.txt` "EXEC OK | elapsed seconds: 563.3 | cells: 50 | errors: 0 | inline images: 12". First run failed at cell 37 on a qcut Interval-vs-float sort, fixed (non-NaN quartile edges only) and re-executed as the delivered run. See `phase12_verification_log.md` §1/§2. |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed its full clean-kernel delivered run in Phase 12 (563.3 s, 0 errors). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. The pre-exec copy (`65-final.pre-exec.ipynb`, 115,807 B) was deliberately **not** shipped. |
| "0.8627" in the notebook | PASS — **2 occurrences** in the notebook JSON (cell 50 source + its output), both the same disclosure line: "the originally published 0.8627 / 0.9438 is disclosed as inflated by same-period signal features that leak the target; it is never presented as the honest result." |
| Last cell | PASS — final headline cell (M11): writes `results_summary.csv` with provenance labels; final headline printed (XGBoost test 0.7921 / ROC-AUC 0.8500 / F1 0.7264). Demo (cell 34): P = 0.0555 / 0.4803 / 0.7020, 3/3 correct, Wilson [0.44, 1.00]. |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 211 paragraphs, 26 tables, 10 inline shapes |
| Sections | PASS — **14/14** present: Title block + 13 Heading 1s (Abstract, Keywords, 1. Introduction, 2. Related Work, 3. Research Gap and Contributions, 4. Materials and Methodology, 5. Experimental Setup, 6. Results, 7. Discussion, 8. Limitations and Threats to Validity, 9. Ethical Considerations, 10. Conclusion and Future Work, References). |
| Figures embedded | PASS — **10** inline shapes |
| Figure captions | PASS — **10/10** caption paragraphs ("Figure 1" … "Figure 10") |
| Table captions | PASS — **26/26** caption paragraphs ("Table 1" … "Table 26") |
| References | PASS — **23** reference-entry paragraphs ([1]–[23]) |
| Key numbers | PASS — counts in the DOCX (paragraphs + tables): 0.7921 ×32, 0.8500 ×11, 0.7264 ×13, 0.7672 ×3, 0.8308 ×4, 0.8627 ×10, 0.9438 ×3, 0.7865 ×2, 0.7975 ×2, 0.7875 ×10, 0.8489 ×4, 0.7238 ×4, 0.6792 ×6, 0.8031 ×3, 0.6536 ×3, 0.6556 ×7, 0.6545 ×6, 0.8015 ×7, 10,729 ×2, 2,219 ×6, 2,103 ×7, 5,736 ×2, 138,673 ×15, 15,006 ×4, 16,918 ×9, 49,471 ×3, 0.3987 ×5, 0.4901 ×5, 0.8119 ×4, 0.7953 ×11, 0.7744 ×3, 0.1087 ×7, 0.1480 ×1, 0.0450 ×3 |
| "16,918" contexts | PASS — all 9 occurrences are in the raw-reference-file context ("16,918 US registrants in the reference file", "16,918 registrants raw"); the modelled set is stated alongside as 15,006 companies / 138,673 company-years in the same sentences. The banned claim "16,918 registrants for the modelled set" does not occur. |
| Licence + status | PASS — "NOT SUBMITTED" ×4 in body text (title page, reading note, licence note, footer note); "licence is NOT STATED" ×1; "U.S. Government Works" ×2, both stating the dataset licence is NOT STATED and that the assertion is not repeated as fact |
| Banned-claim sweep | PASS — "leakage-free" ×0; "SOTA" ×0; "state-of-the-art" ×1, describing Zavitsanos et al. 2024's own reported claim ("report state-of-the-art results against recent approaches", with the note that specific numbers were not retrieved so none are quoted) — not a claim about this paper; "beats Beneish" ×1, only in the prohibition sentence "no head-to-head beats-Beneish-or-Dechow claim is made"; "beats Dechow" ×0; "first classifier" ×9, always scoped "first classifier built on this dataset (published November 2026)" with the "first as far as search can establish" qualification; "fraud detection" ×3 in body text, all negated/qualified (the literature surveyed is fraud-detection work; the paper states its result "must not be presented as fraud detection, misstatement detection, a screening or audit tool…"); "investment advice" ×3, all in the not-investment-advice disclaimer / negations; "0.8627" ×10, every instance in a disclosed-inflated context |
| Byte-identical to Phase 22 DOCX | PASS — md5 `e60272674e3c778760d098738bbef132`; size 1,688,749 bytes |

**Note on word counts:** the Phase 22 record is 17,756 words (content model). This phase's python-docx count is 17,779 words (paragraphs + tables, Python `split()`) — a counting-method artefact, not a content difference; the key-number counts above match the Phase 22 record exactly (see §1, deliverable 3, for the DOCX↔PDF agreement).

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **47 pages** A4 (WeasyPrint 70.0; `pdfinfo` Page size 595.276 × 841.89 pts) |
| Embedded images | PASS — **10 unique embedded images** (`pdfimages -list`: 10 rows of type `image`; the 10 additional `smask` entries are the images' alpha masks, not figures; rendered at 467–500 ppi) |
| Sections | PASS — **13/13** present in the extracted text (Abstract, Keywords, "1. Introduction" … "10. Conclusion", References) plus the title block |
| Figure captions | PASS — **10/10** ("Figure N." matches, one each for 1–10) |
| Table captions | PASS — **26/26** captions |
| Key numbers | PASS — 34 numbers spot-checked against the DOCX (all headline, Wilson/CI, McNemar, confusion-matrix, validation-crown, locked-test, count, Beneish/Dechow, calibration and S1 values): **0 deltas** — every count identical in both outputs. (Phase 22 checked 858 key numbers with the same result: 0 mismatches.) |
| DOCX↔PDF agreement | PASS — the two outputs were built from one content model in `build_paper65.py`, so they cannot drift apart |
| Licence + status | PASS — "SUBMITTED" ×51 = 4 body occurrences + 47 footers ("NOT" ends the first footer line, "SUBMITTED - Page N of 47" the second; 47 "Page N of 47" footers counted), matching the Phase 22 record exactly; "Licence: NOT STATED anywhere" and "Dataset licence - NOT STATED anywhere" both present in the extracted text |
| Banned-claim sweep | PASS — identical to the DOCX on every swept term except two pdftotext/hyphenation artefacts: "beats Beneish" ×0 exact-phrase in the PDF (the DOCX's "beats-Beneish-or-Dechow" is hyphenated, and the same prohibition sentence is present in the PDF as "beats-Beneish-or-Dechow"); "licence is NOT STATED" ×0 exact-phrase (the PDF carries the same statement as "Dataset licence - NOT STATED anywhere" / "Licence: NOT STATED anywhere"). "leakage-free" ×0, "SOTA" ×0, "state-of-the-art" ×1, "first classifier" ×9, "fraud detection" ×3, "investment advice" ×3, "U.S. Government Works" ×2, "0.8627" ×10 — all matching the DOCX. |
| Byte-identical to Phase 22 PDF | PASS — md5 `c02db7585e6c81143e291efd72b7b169`; size 2,066,104 bytes |

**Note on word counts:** `pdftotext` on the PDF gives 18,935 words — higher than the DOCX count because the PDF extraction repeats the running header/footer on every page. Counting artefact only; key-number counts are identical in both outputs.

### Deliverable 4 — `figures/` (10 PNGs) — PASS

| Figure | Size (bytes) | Dimensions (px) | dpi (PIL) | md5 vs `working/65/final/figures/` | Verdict |
|---|---|---|---|---|---|
| fig01_ratio_correlation_heatmap.png | 258,438 | 3000 × 1800 | 299.9994 | `168f9a32e4013eaddc2faa68befaea32` identical | PASS |
| fig02_feature_importance.png | 220,202 | 3000 × 1800 | 299.9994 | `5bf496973d4ff8629128ba201c81c1db` identical | PASS |
| fig03_confusion_matrix.png | 117,306 | 2100 × 1800 | 299.9994 | `a470316fc8b98875c71a4302a4a8a804` identical | PASS |
| fig04_roc_curves.png | 309,283 | 3000 × 1800 | 299.9994 | `a186169403f152eebc770b8970479373` identical | PASS |
| fig05_calibration.png | 262,723 | 3000 × 1800 | 299.9994 | `14a6731dd5239327e44c096a7d1b38b0` identical | PASS |
| fig06_per_year.png | 157,597 | 3000 × 1800 | 299.9994 | `09ecc7270104f6e18141b7e5bc2c0c49` identical | PASS |
| fig07_cv_folds.png | 122,020 | 3000 × 1800 | 299.9994 | `e6560dbc018654b396520808d0284e2e` identical | PASS |
| fig08_threshold_sweep.png | 197,383 | 3000 × 1800 | 299.9994 | `8a8e04fca71d092d462cf07b0710b356` identical | PASS |
| fig09_model_comparison.png | 165,375 | 3000 × 1800 | 299.9994 | `0bc855f327a41f7fd5877f08d3a355d9` identical | PASS |
| fig10_ablation.png | 147,424 | 3000 × 1800 | 299.9994 | `19b172a69359855f6073280a6dcff4eb` identical | PASS |

**Visual verification (Phase 12, carried over — the bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies):** all 10 visually checked in Phase 12 as the 300-dpi set (fig03 confusion matrix TN 10,729 / FP 2,219 / FN 2,103 / TP 5,736; fig02 corrected feature importance with rest_prev1 first). No figure was re-rendered in this phase.

### Deliverable 5 — `phase2_dataset_audit.md` — PASS

Phase 2 record reproduced in full (23,504 B, byte-identical to `working/65/phase2_dataset_audit.md`, md5 `fe2aae3002bf8930736cc31bb040b2d4`). Spot-check: verdict FAIL — CRITICAL LEAK (65-A Step 0 leak proof reproduces exactly: P(restated=1 | sig_rows>0) = 0.6101 vs 0.0000); licence not stated anywhere; 11 issues (Critical 1, Major 3, Minor 3, Info 4). PASS.

### Deliverable 6 — `phase3_code_audit.md` — PASS

Phase 3 record reproduced in full (26,581 B, byte-identical, md5 `362e6395b42347bb5b0e1377e809c677`). Spot-check: verdict NEEDS CORRECTION; original re-executed cleanly (39.8 s, 0 errors, leaking headline 0.8627/0.9438 reproduced exactly); corrected notebook executed (91.7 s, 0 errors) — cleaned headline 0.7921/0.8500 agrees exactly with 65-A on every reported number; 14 issues (Critical 1, Major 1, Minor 6, Info 6). PASS.

### Deliverable 7 — `phase4_novelty.md` — PASS

Phase 4 record reproduced in full (76,063 B, byte-identical, md5 `0d18f4f5fa77d69ecd51d9ce99f2a63d`). Spot-check: verdict NOVELTY NARROWED; 20 sources surveyed, all DOIs/URLs verified by search; "first ML model on restatements" FALSE (Dutta et al. 2017); "first time-based split" FALSE (Cecchini 2010, Bao 2020, Zavitsanos 2021, Filfilan 2026); surviving novelty is the leak measurement + proof a PIT filter cannot fix it, the cleaned benchmark with partial Beneish/Dechow comparators, the strict-PIT bound and the as-filed reconstruction; ratings Strong E, Moderate C/D/F/H, Weak A/G/I/J, None B and J; 22 banned claims; 11 open items. PASS.

### Deliverable 8 — `phase5_6_model_validation.md` — PASS

Phases 5+6 record reproduced in full (47,862 B, byte-identical, md5 `64e7bf28f9f32980376120c8d694d63d`). Spot-check: 8-check tally 4 PASS / 1 qualified PASS / 2 PARTIAL / 1 FAIL (model selection uses the held-out test set; CV would pick LightGBM 0.8318 over XGBoost 0.8308); independent refit reproduces the corrected run exactly (max abs delta 0.0000 on all 48 metric values); Wilson XGB test [0.7865, 0.7975]; bootstrap 10k F1 [0.7185, 0.7343], ROC-AUC [0.8445, 0.8555]; calibration poor (Brier 0.1598, ECE 0.1087); rest-prev1-only rule beats the full model on accuracy (0.7953 vs 0.7921 test, ns); 13 issues (0 critical, 5 major, 8 minor). PASS.

### Deliverable 9 — `phase7_8_graphs_consistency.md` — PASS

Phases 7+8 record reproduced in full (50,055 B, byte-identical, md5 `58c9687c889655ebf808a1d2cf1ca2b3`). Spot-check: Phase 7 verdict — published figures PASS 2, FAIL 0 on arithmetic (every plotted value verifies exactly), but both depict the pre-correction leaking run with no qualification; corrected fig02 exists only in working/65; missing figures listed (confusion matrix, ROC, calibration, per-year, CV-fold, threshold, model-comparison, ablation); both figures ~100 dpi, no captions/`n`. Phase 8 verdict: 2 Critical, 4 Major, 12 Minor (18 total) — leaking 0.8627 presented as the "Honest headline result" (11× REPORT, 3× README); "no future information leaks into training" false as implemented; two target definitions unreconciled (20.74%/47,732 vs 35.67%/49,471). PASS.

### Deliverable 10 — `phase9_10_domain_robustness.md` — PASS

Phases 9+10 record reproduced in full (112,402 B, byte-identical, md5 `bab921d63579c5a40d7e420a8f65b990`). Spot-check: cleaned model is a history-driven restatement sorter that cannot see a first-time restatement coming (recall 0.155, F1 0.216, below the majority baseline on first-time rows); 98.0% of misses are first-time restaters; 69.2% of false alarms are repeat restaters; significantly worse than its own ratio-free ablation (0.8015, McNemar p = 1.3e-12); calibration ECE 0.1087 (a quoted "70% chance" is really ~61%); strict-PIT floor 0.6757; per-year 2025 pulls the headline up (pooled 2023–2024: 0.7814/0.8330); 28 verbatim overreaching sentences catalogued with corrected wording; validation design written (§15, not executed in that phase); 20 issues (0 critical, 7 major, 9 minor, 4 info). PASS.

### Deliverable 11 — `phase11_reviewer_simulation.md` — PASS

Phase 11 record reproduced in full (118,011 B, byte-identical, md5 `64b5b1f4339ca051100eb12f08370133`). All three verdicts present: R1 Major Revision; R2 Major Revision conditional on the §15 validation redesign being executed (Reject if text-only revision); R3 Reject as a fraud/misstatement-detection or audit-tool paper / Major Revision as a leakage-audited benchmark-methods paper. Counts present: MUST-FIX 12 / SHOULD-FIX 9 / NICE-TO-HAVE 6 / CANNOT-FIX 6 = 33 items. Target venue Expert Systems with Applications, fallback EPJ Data Science (verified by web search 8 Dec 2026). Simulation disclaimer present (does not guarantee acceptance). PASS.

### Deliverable 12 — `phase12_verification_log.md` — PASS

Phase 12 record reproduced in full (26,763 B, byte-identical to `working/65/final/phase12_verification_log.md`, md5 `1a8215bfb49e28e1eb8d240c76cd49d3`). Spot-check: delivered run 563.3 s; 0.7921 / 0.8500 / 0.7264; MUST-FIX 12/12 DONE; SHOULD-FIX 8/9 DONE, 1 PARTIAL (S7 search-only); NICE-TO-HAVE 0/6 attempted; CANNOT-FIX 6/6 disclosed; D65-20 `safe_div` defect (gated numerators, not ratios — verified by exact NaN-aware equality on all 138,673 rows); S2 0.8015 retired as a test-measured artefact; S3 held-out-company 0.8119; S9 Beneish 0.3987 / Dechow 0.4901 reproduce 65-A exactly; S8 84,571 dropped rows characterised; originals 6/6 md5 OK. PASS.

### Deliverable 13 — `REPORT-corrected.md` — PASS (with a flagged erratum — see §3)

Delivery copy of the Phase 12 corrected report (78,857 B, md5 `37351c29e733b4667704ccb3332c49b2`), byte-identical to `working/65/final/REPORT-corrected.md`. The `working/65/final/` source copy was **not** edited. Checks on the delivered copy: **11,929 words** (`wc -w`, the Phase 12 method — matches the Phase 12 record exactly); **496 lines** (`wc -l` — matches the Phase 12 record exactly); headline count 0.7921 ×23; **0 placeholders** — grep for `TODO` / `TBD` / `PLACEHOLDER` / `XXX` / `to be filled` returns 0 hits (the only "placeholder" hits are the legitimate data term `placeholder cik 0000000000`). "0.8627" ×6 occurrences on 5 lines, all in disclosed-inflated contexts (line 470 carries it twice: "The published 0.8627 cannot be un-published. The originally published 0.8627 … is disclosed as inflated…"), matching the Phase 12 log's "5 lines". **§11 erratum:** line 436 attributes DOI 10.1145/3490354.3494453 to "Karakatsanis, Chalkiadakis & Tsapatsoulis, Financial fraud detection using machine learning on imbalanced data" — that attribution is WRONG; the DOI belongs to Zavitsanos et al. 2021, "Financial misstatement detection: a realistic evaluation" (verified in Phase 4 and by web search in Phase 22). The error is flagged in §3 of this checklist and in the README erratum note; the Phase 22 paper carries the correct citation. The delivered copy was not edited, so the error is preserved as part of the Phase 12 record and the correction lives in the paper. PASS (as a faithful copy of the Phase 12 record, with the erratum flagged).

### Deliverable 14 — `results_summary.csv` — PASS

Consolidated results table (2,010 B, md5 `07680fa4fdaac00bea5bc42133c23594`, 14 lines = header + 12 data rows + trailing newline), byte-identical to `working/65/final/results_summary.csv`. Rows: Dummy-majority baseline (0.6229) + Logistic Regression / RandomForest / XGBoost / LightGBM on val and test (XGBoost test 0.7921 / 0.7264 / 0.8500, Wilson [0.7865, 0.7975], `selected_by_validation=yes`) + rest-prev1-only rule (test 0.7953) + S1 refit LightGBM (test 0.7875, upper bound) + S1 strict-PIT XGBoost refit (test 0.6792 / F1 0.6536, primary headline under the redesign). Every row carries a provenance column and Wilson columns where applicable. Shipped here per the Phase 13/14/15 task — Projects 58–62 did not ship their consolidated CSV; this folder deliberately differs on that one point, and the difference is recorded in the README and in `build_log.md`. PASS.

### Deliverable 15 — `build_log.md` — PASS (this delivery's build record)

Phase 13 build record: what was copied, from where, with byte-identity hashes. PASS.

### Deliverable 16 — `verification_log.md` — PASS (this delivery's QC summary)

Phase 14 QC summary record; the full per-deliverable record is this checklist. PASS.

### Deliverable 17 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the not-shipped files (§4); licence NOT STATED + NOT SUBMITTED status (§2); Section 18 status recommendation (§6).

### Deliverable 18 — `README.md` — PASS

Delivery index: what each file is, headline results with their qualifications (0.7921 / 0.8500 / 0.7264 / 0.8627 disclosed-inflated / S1 crown LightGBM 0.6556 / strict-PIT refit 0.6792 / rest-prev1 rule 0.7953 / first-time recall 0.155 / D65-20 disclosure), licence NOT STATED + paper NOT SUBMITTED, how to reproduce, how to verify checksums (`sha256sum -c SHA256SUMS.txt`), the deliverable-filename decision, the figures-folder name, the §11 erratum note, and the not-shipped files. Headline numbers in the README were checked against the notebook/paper (0.7921, 0.8500, 0.7264, 0.7672, 0.8308, 0.8627, 0.9438, 0.6556, 0.6545, 0.6792, 0.8031, 0.6536, 0.8015, 0.7953, 0.3987, 0.4901, 0.8119, 138,673, 15,006, 16,918, 49,471, 563.3 s). PASS.

### Deliverable 19 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

## 2. Licence status — NOT STATED (verified, not a placeholder)

- The dataset licence is **NOT STATED anywhere** — verified by re-check in Phase 12 (8 Dec 2026): the Kaggle page Licence section is empty, and no licence statement exists in the retrieved sources. No licence was invented, and the "U.S. Government Works" assertion from 65-A is explicitly NOT repeated as fact (paper: "U.S. Government Works" ×2, both in that negation).
- The paper carries the licence status + "Manuscript status: NOT SUBMITTED" on its title page in both DOCX and PDF (verified in §1: "NOT SUBMITTED" ×4 in the DOCX body; the PDF's 51 "SUBMITTED" instances are the 4 body occurrences plus the same notice in the running footer of all 47 pages).
- Authorship: the paper names the project owner (Muhammad Zain Mushtaq).
- **The paper is NOT SUBMITTED.** Unlike Projects 60/61, where the licence was the blocker, here the licence is *unresolved* (NOT STATED) and the blockers are the Phase 11 conditions (12 MUST-FIX executed, S1 executed with its near-tie crown disclosed) plus the missing 8-K validation arm and the D65-20 re-run on true ratios (see §6).

## 3. QC failures — NONE (one flagged erratum, not a failure of this phase)

**Nothing failed QC in this phase.** All 19 deliverables passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived.

**Flagged erratum (in a shipped source file, not introduced by this phase):** `REPORT-corrected.md` §11, line 436, attributes DOI 10.1145/3490354.3494453 to Karakatsanis, Chalkiadakis & Tsapatsoulis, "Financial fraud detection using machine learning on imbalanced data". That attribution is wrong: the DOI belongs to Zavitsanos et al. 2021, "Financial misstatement detection: a realistic evaluation" (Phase 4 listing, confirmed by web search in Phase 22). The Phase 22 paper follows the verified Phase 4 version, so the paper is correct and the error exists only in the Phase 12 corrected-report record. The delivered copy was deliberately NOT edited (it is the Phase 12 record, byte-identical to its source); the correction is carried by the paper and flagged in the README erratum note and here. Do not propagate the wrong attribution into any new file.

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- The notebook's 1 stderr output (cell 37, tqdm IProgress warning) is a library warning from the delivered run, not an error; the notebook has 0 error outputs and 0 failed cells.
- The PDF exact-phrase count deltas ("beats Beneish" ×0 vs DOCX ×1; "licence is NOT STATED" ×0 vs DOCX ×1) are pdftotext/hyphenation artefacts — the same prohibition sentence ("no head-to-head beats-Beneish-or-Dechow claim is made") and the same licence statement ("Dataset licence - NOT STATED anywhere" / "Licence: NOT STATED anywhere") are present in the PDF. Not content drift.
- The DOCX word count via python-docx (17,779) vs the Phase 22 record (17,756) and PDF `pdftotext` word count (18,935) — counting/extraction artefacts only (running header/footer repeated in the PDF extraction); key-number counts are identical in both outputs. Not a QC failure.
- The REPORT-corrected.md "0.8627" count: 6 occurrences on 5 lines (line 470 carries it twice). The Phase 12 log §6 states "5 lines"; the measured count is 6 occurrences on those 5 lines. All six are in disclosed-inflated contexts. The Phase 12 log counts lines, this checklist counts occurrences; both are correct on their own basis. Not a QC failure.
- The Phase 22 cross-check's 12 flagged string-count deltas are all footer/line-break artefacts, investigated in `phase22_crosscheck.md` (3 Table 7 Wilson CIs wrapped across lines with all 3 low and 3 high bounds present once each; 9 footer/page-number artefacts). Not content drift.
- S7 search-only "first", D65-20, the 65-A inherited defects, the 8-K validation not done, no external validation and no market data are **disclosed limitations**, stated in the paper's Abstract and Limitations sections and in `Verification_Checklist.md` §6 — not QC failures, and not hidden.

## 4. Phase 22 residuals — none open; excluded artifacts — none with a wrong number

**No open Phase 22 residuals.** The Phase 22 cross-check record lists no unresolved residual for Project 65: the two discrepancies against REPORT-corrected.md (the §11 DOI attribution and the Cecchini 2010 title) were resolved in favour of the verified sources before the build, the paper was built once, passed the cross-check on the first build, and was not rebuilt. The §11 DOI error remains only in the Phase 12 report record, flagged in §3 above — it is a record error, not an open cross-check residual, because the paper (the deliverable that cites the DOI) is correct.

### Excluded artifacts — none

The wrong-number exclusion sweep (the Project 60 `phase5_6_nearduplicates.json` rule) was run over every shipped file: grep for the banned claims as positive assertions — fraud/misstatement detection as a claim, investment advice, a deployed audit/screening tool, unqualified "leakage-free", unqualified "first point-in-time", "first ML model on restatements", "0.8627/0.9438" as the honest result, "U.S. Government Works" licence as fact, "16,918 registrants" for the modelled set — across `Alg/` returns only correction-record negations, disclaimers, and the disclosed-inflated contexts documented in §1 (deliverables 2, 3 and 13). **No shipped file carries a known-wrong number as a fact, so nothing was excluded.**

**Deliberately not shipped (pattern, not a wrong number):** the pre-execution clean notebook (`65-final.pre-exec.ipynb`, 115,807 B) and the build/run artefacts (`final/run/` if any, `exec_log.txt`, `exec_start_epoch.txt`, `exec_end_epoch.txt`, `cell_outputs.txt`, `phase22_crosscheck.md`, `crosscheck65.py`, `build_paper65.py`, `build_final.py`, `execute_final.py`, `Project_Final_Report.html`, `pre_run_md5.txt`, `post_run_md5.txt`) remain in `working/65/final/` and `working/65/`, unedited. **Deliberately shipped here (differs from 58–62):** `results_summary.csv` — the Phase 13/14/15 task for this project names it as part of the delivery structure; the difference from the 58–62 pattern is recorded in the README and in §1, deliverable 14.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist and the README), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_65_SEC_Fundamentals.zip` contains the complete `Project_65_SEC_Fundamentals/` folder (extracts to `Project_65_SEC_Fundamentals/Alg/...`). The ZIP was built fresh (never appended), extracted to a temp dir and verified: all 19 deliverables present (28 files including the 10 figures), unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the audit log (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report and the audit log).
- Originals untouched: nothing under the originals tree was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Re-verified after this phase's work: `md5sum -c working/65/final/pre_run_md5.txt` from inside `~/workspace/kaggle-original/65-sec-fundamentals/` — **6/6 OK, 0 FAILED**. Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS (PROPOSED)

**Proposed label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED). Proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label.

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (50 code cells, 0 markdown, 0 comments, 0 docstrings) executes clean from a clean kernel (Phase 12, delivered run 563.3 s, 0 errors) and the shipped executed copy is byte-identical to the Phase 12 final notebook.
- Every headline number that can be checked reproduces exactly (Phase 3 clean-kernel re-execution, 0 differing cells; Phase 5+6 independent refits, 0.0000 deltas on all 48 metric values; Phase 12 headline reproduction table, every row matched; Phase 22 DOCX↔PDF key-number cross-check, 0 mismatches across 858 numbers; this phase's 34-number DOCX↔PDF spot-check, 0 deltas; the 1,173-token number sweep, 0 ungrounded numbers).
- All 12 MUST-FIX reviewer items were implemented; the validation redesign R2 conditioned its verdict on was executed (S1: fit ≤2018, selection 2019–2020, locked test 2023–2025; LightGBM crowned by selection F1 0.6556 vs XGBoost 0.6545, a near-tie) and its primary headline is the strict-PIT refit (0.6792 / 0.8031 / F1 0.6536); the ratio-pruning study (S2), held-out-company split (S3), target arms (S4), calibration + per-sector thresholds (S5), SHAP/permutation (S6), dropped-rows characterisation (S8) and Beneish/Dechow recomputation (S9, reproducing 65-A exactly) were all executed.
- The figures are the 300-dpi set, visually checked, byte-identical to the Phase 12 verified figures.
- The leaking headline 0.8627/0.9438 is disclosed only as inflated everywhere it appears, and the D65-20 defect is disclosed in the paper's Abstract, §4.3, §6.9, §7.3, §8, §10 and the appendix — not hidden.

**Why not VERIFIED:** seven limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **D65-20 — the "recomputed ratios" are gated numerators, not ratios.** `safe_div` returns its numerator and never divides (verified by exact equality on all 138,673 rows). All model numbers are for the as-built features; a re-run on true ratios is future work, not done. The Beneish GMI/LVGI/TATA components built from them inherit the scaling caveat.
2. **S7 "first" is search-only.** The Kaggle Code tab was not opened live, so "first classifier built on this dataset" stands only as "first as far as search can establish".
3. **The test set was spent on selection.** The original project selected by test accuracy with no validation split; the headline is bounded (winner's-curse bound 0.0000 acc / 0.00002 F1) but the procedure cannot be retroactively un-spent, and the S1 crown (LightGBM, 0.6556) does not transfer to the locked test as a headline (final-status refit 0.7875 is an upper bound only).
4. **The model cannot see a first-time restatement coming.** First-time-restater recall is 0.155 (below the majority baseline on those rows); 98.0% of misses are first-time restaters; the rest-prev1-only rule beats the full model on accuracy (0.7953 vs 0.7921, ns) — the model's edge is ranking (AUC 0.8500 vs 0.7744) and F1, not accuracy.
5. **Licence NOT STATED.** No licence statement exists for the dataset in any retrieved source, so the paper is not submittable as-is without the Phase 11 conditions and a licence resolution.
6. **8-K Item 4.02 validation not done; no external validation; no market data.** The stretch venue (The Journal of Finance and Data Science) is gated on the 8-K arm; no returns, profit, investment-advice, fraud-detection or audit-tool sentence is supportable, so the paper is a leakage-audited benchmark-methods paper only.
7. **65-A inherited defects noted for the 65-A audit** (inflated univariate AUCs, §31 selection claim) and the REPORT-corrected.md §11 DOI attribution error (§3 above) remain in the record; the paper itself is correct on both points.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (every MUST-FIX item is implemented; the residuals above are missing experiments and disclosed limitations, not wrong results in the shipped files). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the missing items block *submission as-is without the Phase 11 conditions*, not verification of the work that was done. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified to the extent the data and machine allow, and the limitations that remain are disclosed in the paper's Abstract and Limitations sections, not hidden.
