# Verification Log — Project 65: SEC Fundamentals (Phase 14)

- **Date:** 8 December 2026
- **Worker:** Phases 13/14/15 delivery worker (parent orchestrator 0eb536b7)
- **Delivery folder:** `~/workspace/master-research-audit/Project_65_SEC_Fundamentals/Alg/`
- **Full record:** `Verification_Checklist.md` (per-deliverable PASS/FAIL with measured values). This file is the summary.

## Summary — 0 QC failures

All 19 deliverables passed every check. No file was re-done, no number was altered to pass a check, and no check was waived.

| # | Deliverable | Verdict |
|---|---|---|
| 1 | `65-final.ipynb` | PASS — 50 code cells, 0 md, 0 comments, 0 docstrings, exec 1–50, 0 errors, 12 inline PNGs; md5-identical to Phase 12 final (1 stderr output: cell 37 tqdm IProgress warning, not an error) |
| 2 | `Project_Final_Report.docx` | PASS — 211 paras, 26 tables, 10 inline shapes, 14/14 sections, 10/10 figure captions, 26/26 table captions, 23 references; md5-identical to Phase 22 DOCX |
| 3 | `Project_Final_Report.pdf` | PASS — 47 pages A4, 10 embedded images, 13/13 sections + title; 34-number DOCX↔PDF spot-check, 0 deltas; md5-identical to Phase 22 PDF |
| 4 | `figures/` (10 PNGs) | PASS — all 300 dpi, md5-identical to Phase 12 verified figures |
| 5 | `phase2_dataset_audit.md` | PASS — byte-identical to source |
| 6 | `phase3_code_audit.md` | PASS — byte-identical to source |
| 7 | `phase4_novelty.md` | PASS — byte-identical to source |
| 8 | `phase5_6_model_validation.md` | PASS — byte-identical to source |
| 9 | `phase7_8_graphs_consistency.md` | PASS — byte-identical to source |
| 10 | `phase9_10_domain_robustness.md` | PASS — byte-identical to source |
| 11 | `phase11_reviewer_simulation.md` | PASS — byte-identical to source |
| 12 | `phase12_verification_log.md` | PASS — byte-identical to source |
| 13 | `REPORT-corrected.md` | PASS — 11,929 words, 496 lines, 0 placeholders, byte-identical to source; §11 DOI erratum flagged (see below), not edited |
| 14 | `results_summary.csv` | PASS — 12 data rows + header, provenance + Wilson columns, byte-identical to source |
| 15 | `build_log.md` | PASS |
| 16 | `verification_log.md` | PASS (this file) |
| 17 | `Verification_Checklist.md` | PASS |
| 18 | `README.md` | PASS |
| 19 | `SHA256SUMS.txt` | PASS — all files OK in place (see below) |

## Checksums

`SHA256SUMS.txt` (27 entries — every file in `Alg/` except itself) verified with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.

## ZIP verification (Phase 15)

`~/workspace/master-research-audit/Project_65_SEC_Fundamentals.zip` — built fresh (never appended), unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside a full re-extracted copy. ZIP size and SHA-256 are recorded in the audit log (`audit_logs/audit_log_65.md`).

## Originals

Re-verified after this phase's work: `md5sum -c working/65/final/pre_run_md5.txt` from inside `~/workspace/kaggle-original/65-sec-fundamentals/` — **6/6 OK, 0 FAILED**. Nothing was submitted to or modified on Kaggle or GitHub.

## Flagged erratum (not a QC failure)

`REPORT-corrected.md` §11, line 436, attributes DOI 10.1145/3490354.3494453 to Karakatsanis, Chalkiadakis & Tsapatsoulis ("Financial fraud detection using machine learning on imbalanced data"). The DOI belongs to Zavitsanos et al. 2021 ("Financial misstatement detection: a realistic evaluation"). The Phase 22 paper carries the correct citation; the delivered report copy was deliberately not edited (it is the Phase 12 record). Flagged in the README erratum note and in `Verification_Checklist.md` §3. Do not propagate the wrong attribution into any new file.

## Residuals carried forward (not QC failures — disclosed limitations)

D65-20 gated-numerator "ratios" (`safe_div` returns the numerator, never divides — disclosed in the paper's Abstract + §4.3 + §6.9 + §7.3 + §8 + §10 + appendix; re-run on true ratios is future work); S7 "first" search-only (Code tab not opened live); test set spent on selection (winner's-curse bound 0.0000 acc / 0.00002 F1); first-time-restater recall 0.155 (below the majority baseline on those rows); licence NOT STATED (no licence statement exists in any retrieved source); 8-K Item 4.02 validation not done; no external validation; no market data; 65-A inherited defects noted for the 65-A audit (inflated univariate AUCs, §31 selection claim). All are stated in the paper's Abstract and Limitations sections and in `Verification_Checklist.md` §6, which proposes the Section 18 label **VERIFIED WITH LIMITATIONS** (coordinator/parent confirms the final label).
