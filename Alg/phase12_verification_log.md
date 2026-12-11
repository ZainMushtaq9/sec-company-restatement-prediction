# Phase 12 Verification Log — Project 65 (SEC Fundamentals)

**Phase 12 worker session:** 0fcb77a7-aa37-4dd3-9560-8610224977b5 (depth 2/2, parent orchestrator 0eb536b7-5afc-4200-ad00-f796434a3557).
**Date:** 8 December 2026. **Phase 11 plan:** `working/65/phase11_reviewer_simulation.md` (MUST-FIX 12 / SHOULD-FIX 9 / NICE-TO-HAVE 6 / CANNOT-FIX 6 = 33 items).
**Verdicts carried in:** R1 Technical — MAJOR REVISION; R2 Statistical & Methodological — MAJOR REVISION, conditional on the §15 validation redesign being executed, not promised (Reject if text-only revision); R3 Domain — REJECT as fraud/misstatement-detection or audit-tool paper, MAJOR REVISION as leakage-audited benchmark-methods paper. Consolidated: MAJOR REVISION conditional on all 12 MUST-FIX + S1 executed.

## 1. Execution record

| Run | Notebook | Start (epoch) | Elapsed | Cells | Errors | Result |
|---|---|---|---|---|---|---|
| 1 (failed) | `65-final.pre-exec.ipynb` (build 1) | — | ~270 s to failure | 50 attempted | 1 (cell 37) | **FAILED** — see §2 |
| 2 (delivered) | `65-final.pre-exec.ipynb` (build 2, fixed) | 1796716483 | **563.3 s (9.4 min)** | 50 | **0** | **DELIVERED** — `65-final.ipynb` |

- Run 2 exec log (`exec_log.txt`): `EXEC OK | elapsed seconds: 563.3 | cells: 50 | errors: 0 | inline images: 12` — `ERRORS: []` — `EXEC COUNTS: [1 … 50]`.
- Environment: `~/workspace/venv_nb/bin/python` (Python 3.12; xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.9.1, pandas 3.1.1, shap 0.54.1, scipy 1.18.1). System `python3` has no sklearn/xgboost and was never used.
- Data reused from disk only (`~/workspace/kaggle-original/65-sec-fundamentals/data/`, 7 files); nothing re-downloaded. Strict-PIT history columns reused from `working/65/phase5_6_pit_frame.csv`.
- Machine discipline: exactly one heavy execution at a time; no parallel heavy runs. The two runs were sequential, and run 2 started only after run 1 had terminated.
- Builder: `final/build_final.py` (builds the 50-cell notebook from the 35 cells of `working/65/65-corrected.ipynb` plus 15 new cells); executor: `final/execute_final.py` (nbclient, kernel python3, timeout 7200 s, cwd = `final/`).
- Cell outputs dumped to `final/cell_outputs.txt` (1,076 lines) for review; all numbers in this log and in REPORT-corrected.md are read from the executed notebook's stored outputs (or from the audit record where stated).

## 2. Defects found and fixed during Phase 12

### D12-1 — Asset-quartile sort crashed run 1 (fixed, re-executed)

- **Symptom:** run 1 failed at cell 37 (per-group cell) with `TypeError: '<' not supported between instances of 'pandas._libs.interval.Interval' and 'float'`, in `sorted(qs.unique())` where `qs = pd.qcut(test_df["log_assets"], 4, duplicates="drop")`. `log_assets` is NaN for 1,198 test rows, so `qs.unique()` mixes Interval objects with a float NaN, which cannot be sorted.
- **Fix (build_final.py, cell 37):** sort only the non-NaN quartile edges (`sorted([v for v in qs.unique() if pd.notna(v)])`) and print the excluded NaN count (1,198 test rows, excluded from the quartile table). No other `sorted(...unique())` on a categorical exists in the notebook (grep-verified).
- **Re-run:** build 2 rebuilt and executed as run 2; cell 37 now prints the quartile table plus "log_assets NaN rows in test (no quartile, excluded from the quartile table): 1198". No other cell changed.

### D65-20 — NEW verified finding: the "recomputed ratios" are not ratios (disclosed, not fixed by relabelling)

- **Discovery:** the final notebook's M4 cell prints as-filed medians for the `*_o` columns under ratio names (e.g. gross_margin_o median 54,304,000). Reading the source of corrected-notebook cell 24 shows `safe_div(a, b)` returns `np.where(cond, a, np.nan)` — it returns the **numerator** `a` wherever the denominator `b` is present and non-zero; it never divides.
- **Verification (Phase 12, light read-only check, cells 0–24 of `65-corrected.ipynb`, NaN-aware `np.isclose(..., equal_nan=True)` on all 138,673 modelled rows):** gross_margin_o == gross_profit_orig; net_margin_o == net_income_orig; op_margin_o == operating_income_orig; roa_o == net_income_orig; roe_o == net_income_orig; curr_ratio_o == current_assets_orig; debt_equity_o == total_debt_orig; cash_assets_o == cash_and_equivalents_orig; accruals_o == net_income_orig − operating_cash_flow_orig; tata_o == accruals_o; lev_o == current_liabilities_orig.fillna(0) + total_debt_orig.fillna(0). All True. Only `fcf_o` (a genuine difference), the growth features (genuine year-on-year rates) and `beneish_sgi` (a genuine revenue ratio) are computed as labelled.
- **Consequences:** (a) the 14 "ratio" features are gated-numerator (dollar-level) features; (b) the Beneish GMI and LVGI built from them are level ratios, not the published ratios (GMI = previous gross profit / current gross profit; LVGI = current liability level / previous liability level; TATA = net income − operating cash flow in dollars, unscaled by assets); (c) the S2 "ratio-free" arm removes gated-numerator features, and the S9 partial Beneish components inherit the same scaling caveat (SGI, RSST and dROA are computed as published — dROA is net income / average assets, computed fresh in the S9 cell).
- **Disposition:** the features were **not** changed — fixing `safe_div` would change every model number and invalidate the audit record; that is a new study, not a correction loop. All model numbers in this report are for the as-built features. The defect is disclosed prominently in REPORT-corrected.md (§5 step 12 correction box, §7.3, §10 S9, §11 correction note item 6, §13 limitations D65-20 + future-work item 6), and the true as-filed ratio medians are given there (pooled: gross margin 0.3673, net margin 0.0049, operating margin 0.0145, ROA 0.00031, ROE 0.0727, current ratio 1.6176, debt-to-equity 0.4953, cash-to-assets 0.0931, accruals-to-assets −0.0497; split by restated in §5 step 10, computed in the same Phase 12 verification). This defect was present in the original project and in 65-A and was caught by no audit phase before Phase 12.

## 3. Final notebook format check (executed notebook, verified programmatically)

| Check | Result |
|---|---|
| Total cells | 50 |
| Code cells | 50 |
| Markdown cells | **0** |
| Comments (tokenize check over all 50 cells) | **0** |
| Docstrings (AST check over all 50 cells) | **0** |
| Error outputs | **0** |
| Execution counts | **1–50 sequential** |
| Inline images | **12** (10 new figures + 2 base-cell plots) |
| Notebook md5 | `3f553b6f4b18226653ecec0b02180aa0` |
| Figures on disk | 10 PNGs in `final/figures/`, all 300 dpi (299.9994 dpi recorded; 3000×1800 px, fig03 2100×1800) |

## 4. Headline reproduction (delivered run vs audit record)

| Metric | Audit record (Phases 5+6 / 9+10) | Delivered run (cell 32 / 49) | Delta |
|---|---|---|---|
| XGBoost test accuracy | 0.7921 | **0.7921** | 0.0000 |
| XGBoost test ROC-AUC | 0.8500 | **0.8500** | 0.0000 |
| XGBoost test F1 | 0.7264 | **0.7264** | 0.0000 |
| XGBoost test precision / recall | 0.7211 / 0.7317 | **0.7211 / 0.7317** | 0.0000 |
| XGBoost val accuracy / F1 | 0.7672 / 0.6406 | **0.7672 / 0.6406** | 0.0000 |
| XGBoost train accuracy | 0.7954 | **0.7954** | 0.0000 |
| LightGBM test accuracy | 0.7875 | **0.7875** | 0.0000 |
| CV ROC-AUC (prefit prep, XGB folds) | 0.8426 / 0.8326 / 0.8172, mean 0.8308 | **0.8426 / 0.8326 / 0.8172, mean 0.8308** | 0.0000 |
| Wilson 95% CI, XGBoost test acc | [0.7865, 0.7975] | **[0.7865, 0.7975]** | 0.0000 |
| Confusion matrix | TN 10,729 / FP 2,219 / FN 2,103 / TP 5,736 | **TN 10,729 / FP 2,219 / FN 2,103 / TP 5,736** | exact |
| Leaking headline (disclosed only) | 0.8627 / 0.9438 | **0.8627 / 0.9438, disclosed as inflated** | — |

Reproduced exactly. `final/results_summary.csv` was regenerated in-notebook (12 rows, 4 dp, provenance column, Wilson columns, `selected_by_validation` flag).

## 5. New-cell results (delivered run, stored outputs)

- **M4 (cell 35) — target reconciliation.** Exploratory m1s: 47,732 / 230,187 = 0.2074. Modelled: 49,471 / 138,673 = 0.3567. Modelled year table 2009–2025 (rates 0.1912 … 0.3823; full table in REPORT §6). As-filed dollar medians: revenue not-restated $131,841,000 vs restated $257,429,000; assets $247,376,246 vs $482,572,500; net income −$8,861.5 vs $4,792. Modelled coverage: 16,918 registrants raw; 15,955 distinct companies in the annual table; 15,006 companies modelled.
- **M8 (cell 36) — CIs, in-fold CV, seeds.** Wilson test-acc CIs: LR [0.7670, 0.7784], RF [0.7627, 0.7742], XGB [0.7865, 0.7975], LGBM [0.7818, 0.7930]. XGB bootstrap (1,000 resamples, seed 42): accuracy [0.7864, 0.7980], F1 restated [0.7186, 0.7345], F1 not-restated [0.8274, 0.8372], ROC-AUC [0.8446, 0.8554]. In-fold-prep 3-fold TimeSeriesSplit CV ROC-AUC: LR 0.8116 [0.8142, 0.8195, 0.8011] sd 0.0095; RF 0.8197 [0.8300, 0.8276, 0.8014] sd 0.0158; XGB 0.8307 [0.8423, 0.8327, 0.8169] sd 0.0129; LGBM 0.8318 [0.8434, 0.8334, 0.8185] sd 0.0125. XGB 5-seed test accuracy [0.7917, 0.7916, 0.7935, 0.7908, 0.7921], mean 0.7919, sd 0.0010. LGBM seed-invariant [0.7875, 0.7875].
- **M7 (cell 37) — confusion matrix, per-year, per-group.** CM exact (see §4). Per-year: 2023 0.7818 / F1 0.6789 / AUC 0.8256; 2024 0.7809 / 0.7201 / 0.8408; 2025 0.8166 / 0.7792 / 0.8889; pooled 2023–2024 0.7814 / 0.7000 / 0.8330. First-time rows (rest_prev1 = 0): acc 0.7978, F1 0.2156, AUC 0.6806, recall 0.1547, below majority 0.8204; 2,060/2,103 misses (98.0%) are first-time; 1,536/2,219 false alarms (69.2%) are repeat restaters that did not restate. Panel overlap: 81.58% of test rows are train CIKs (5,844 of 7,267 test CIKs in train). Full per-group tables (rest_count 0–3, exchange, asset quartiles, n_missing_fin bands, SIC2 top 6) in REPORT §7.2.
- **M8/S5 (cell 38) — calibration.** Brier / log-loss / ECE-10: LR 0.1729 / 0.5239 / 0.1301; RF 0.1766 / 0.5311 / 0.1479; XGB 0.1598 / 0.4904 / 0.1087; LGBM 0.1600 / 0.4903 / 0.1063. Raw XGB over-predicts in every bin below 0.86; the [0.6, 0.7) bin shows a quoted "70% chance" is really ~61%. Recalibrator choice by Brier on the held-out half of validation: Platt 0.1484, isotonic 0.1475 — isotonic chosen, fit on full validation. Recalibrated XGB (test): Brier 0.1480, log-loss 0.4622, ECE-10 0.0450, ECE-5 0.0436. Per-group ECE-10: rest_prev1 = 0 → 0.1341; rest_prev1 = 1 → 0.0612; 2023 → 0.1179; 2024 → 0.0738; 2025 → 0.1402.
- **S1 (cell 39) — validation redesign.** Fit ≤2018: 84,568 rows (37.39%); selection 2019–2020: 16,300 rows (30.3%); locked test 20,787 (37.71%). Inner CV (fit set): LR 0.8124, RF 0.8252, XGB 0.8350, LGBM 0.8351. Selection-set F1: LR 0.6264, RF 0.6080, XGB 0.6545, **LGBM 0.6556 (crowned)**; selection accuracy LGBM 0.7703, XGB 0.7712. Strict-PIT XGBoost on selection: F1 0.5770, ROC-AUC 0.7701, accuracy 0.6528. Per-year selection (crowned model): 2019 F1 0.6566, 2020 F1 0.6547. 90% gate on the selection set not cleared (best selection F1 0.6556).
- **S2 (cell 40) — ratio-pruning at 3 seeds.** Selection-set means (F1 / accuracy): full 99 — 0.6550 ± 0.0005 / 0.7715 ± 0.0003; ratio-free 85 — 0.6477 ± 0.0006 / 0.7676 ± 0.0005; growth-free 95 — 0.6530 ± 0.0005 / 0.7701 ± 0.0010. **Neither adopted** (gains −0.0073 / −0.0020 vs pooled SDs 0.0008 / 0.0007). Test verification (seed 42, not used for the decision) reproduces the audit numbers exactly: full 0.7921 / 0.7264 / 0.8500; ratio-free 0.8015 / 0.7330 / 0.8480; growth-free 0.7954 / 0.7285 / 0.8506; history-only 0.7953 / 0.7174 / 0.8039; ratios-only 0.5676 / 0.5967 / 0.6953; drop-history 0.5745 / 0.6057 / 0.7126. **The 0.8015 gain is retired as a test-measured artefact.**
- **S1 refit (cell 41).** LightGBM refit (fit + selection, evaluated once on locked test): F1 0.7238, ROC-AUC 0.8489, accuracy 0.7875 — numerically identical to the standard-split LightGBM because fit + selection is the same 100,868 rows as the original train set. Strict-PIT XGBoost refit (once on locked test): F1 0.6536, ROC-AUC 0.8031, accuracy 0.6792 (primary headline under the redesign; consistent with the Phase 9+10 strict-PIT bound 0.6757 / 0.8034).
- **S3 (cell 42) — held-out-company.** Train CIKs 13,377; held out 2,675. Held-out-company train rows (n = 20,388): F1 0.7172, ROC-AUC 0.8501, accuracy 0.7868. Held-out-company test rows (n = 3,588): F1 0.7675, ROC-AUC 0.8634, accuracy 0.8119 — **no collapse on unseen companies; the headline is a within-company score but is not inflated by the overlap.**
- **S4 (cell 43) — target arms.** ≥5% rule: modelled positive rate 0.2876, test positive rate 0.2948, F1 0.6731, ROC-AUC 0.8457, accuracy 0.7966. NI/revenue-only rule: modelled 0.2235, test 0.1843, F1 0.6594, ROC-AUC 0.8835, accuracy 0.8568.
- **S5 (cell 44) — per-sector thresholds.** Global tuned threshold 0.55 (validation F1 0.642): test 0.7991 / F1 0.7267 (FP 1,890, FN 2,286). Per-sector: SIC2 67 tuned 0.75 → test 0.8552 / F1 0.8000 (vs 0.7511 / 0.7206 at 0.5); SIC2 28 tuned 0.40 → 0.7457 / 0.6471 (worse); SIC2 60 tuned 0.35 → 0.9228 / 0.6783; 73/38/36 unchanged at 0.50. Combined per-sector: accuracy 0.7942, F1 0.7284. SIC2 67 ECE-10 0.1482.
- **S6 (cell 45) — SHAP / permutation.** Mean |SHAP| top 5: rest_prev1 0.8445, rest_count_prev3 0.2220, n_missing_fin 0.2174, n_metrics_reported 0.2094, gr_net_income 0.1192 (full top 15 in REPORT §7.3). Permutation top 5: rest_prev1 0.1794 ± 0.0068, log_revenue 0.0233 ± 0.0013, n_metrics_reported 0.0210 ± 0.0018, rest_count_prev3 0.0173 ± 0.0019, log_assets 0.0150 ± 0.0009. First-time misses (n = 2,060) top SHAP: rest_prev1 0.6636, rest_count_prev3 0.2031, n_missing_fin 0.1700; repeat hits (n = 5,359) top SHAP: rest_prev1 1.2188, rest_count_prev3 0.2785, n_metrics_reported 0.1281. SHAP 0.54.1 available in venv_nb; no library gap.
- **S8 (cell 46) — dropped rows.** 84,571 dropped (36.8% of 223,244). By year: 2009 41 (0.57%) … 2025 5,444 (46.28%) (full table in REPORT §10). Exchange: missing 37,584; Nasdaq 21,734; NYSE 18,623; OTC 6,589; CBOE 41. Period-start missing: dropped 99.9% vs kept 12.89%. Financial columns present: 1 col — 84,492; 2 — 52; 3 — 26; 4 — 1. Exploratory m1s rate: dropped 0.0 vs kept 0.3418.
- **S9 (cell 47) — Beneish/Dechow recomputation.** Partial Beneish ROC-AUC **0.3987** (acc 0.5771, prec 0.3837, rec 0.2004, F1 0.2633, AP 0.3426); partial Dechow **0.4901** (acc 0.6204, prec 0.2783, rec 0.0041, F1 0.0080, AP 0.3692) — **reproduce 65-A exactly**. Complete-case: 0.5005 (n = 6,321) / 0.4905 (n = 4,066). Univariate: GMI 0.5158, SGI 0.6091, LVGI 0.5565, TATA 0.3988, RSST 0.4904, dROA 0.4979. Dechow F > 1.85 share 0.0045. rest-prev1 rule: 0.7953 / F1 0.7174 / ROC-AUC 0.7744.
- **M9 (cell 48) — figures.** 10 figures saved at 300 dpi + shown inline (see §3).
- **M11 (cell 49) — final headline + CSV.** F1-led headline printed; `results_summary.csv` written (12 rows). Demo (cell 34): P = 0.0555 / 0.4803 / 0.7020, 3/3 correct, Wilson [0.44, 1.00].
- **Base-cell edits verified in the delivered run:** cell 24 prints the qualified point-in-time wording with the strict-PIT bound (M2); cell 32 selects by validation F1 (XGBoost val F1 0.6406) with the winner's-curse bound (0.0000 acc / 0.00002 F1), the CV ranking (LightGBM first, 0.8318 vs 0.8308) and the F1-terms gate (M5); threshold sweep best val 0.7 → val 0.8017, test 0.8060.

## 6. Corrected-report verification (`final/REPORT-corrected.md`)

- Size: **78,857 bytes, 496 lines, 11,929 words.** Placeholders: **0** (the only "placeholder" hits are the legitimate data term `placeholder cik 0000000000`).
- 0.8627 / 0.9438 / 0.8314 occurrences: **5 lines, every one labelled "originally published / disclosed as inflated"** — never presented as the honest result.
- All 28 overreaching sentences (O-1–O-28) rewritten to the Phase 9+10 §17 corrected wordings, with the Phase 11 §4.3 M1–M12 exact replacements applied where they differ (M1 headline, M2 point-in-time wording + strict-PIT bound, M3 cleaned importance + sig>0-only AUCs, M4 target reconciliation, M5 validation selection + re-crowning, M7 per-group/per-year tables + first-time failure in the abstract, M8 CIs + calibration + recalibration, M9 figure set, M10 remaining sentences, M11 CSV provenance / 99 features / loader order / roundings, M12 licence + dataset URL + tool citations).
- Title reframed per Phase 11 §4.7; abstract carries the §4.7 scope sentence and the §6 contribution sentence (updated with the S1/S2/S3/S9 results and the D65-20 disclosure). Not-investment-advice / not-a-deployment disclaimer present (abstract, §2, §13).
- 65-A correction note (§11): 6 items with line numbers — §31/95 validation-selection claim; line 80 inflated AUCs + NaN→0 note + sig>0-only values; lines 45/224 "U.S. Government Works" licence assertion removed; line 186 population-std CV "±" (0.0104 → sample std 0.0128 + per-fold scores); lines 5/13 "first honest point-in-time" narrowed; plus item 6, the Beneish component scaling found in this revision (D65-20). **65-A's own deliverables were not edited.**
- README repeats: the 8 README sentences carrying the same overreaching wordings are covered by the same corrected wordings (listed here, not re-printed in the report): title line (O-1 + O-12), "Honest result" (O-2), the 90% sentence (O-3), the demo paragraph (O-25), the figure caption (O-6/O-17). The README file itself was not edited (it is an original).
- Cross-checks fixed while writing the report (all verified against stored outputs): §8 CV–test gap uses prefit-prep CV mean 0.8308 (gap 0.0192); Logistic Regression train–test gap −0.0062; the S7 cross-reference points to §10.

## 7. MUST-FIX disposition — 12/12 DONE

| # | Item | Disposition | Evidence |
|---|---|---|---|
| M1 | Headline rewrite to 0.7921/0.8500; 0.8627 only as disclosed inflated | **DONE** | REPORT §2/§7.1/§8; notebook cells 32, 49; §4 of this log |
| M2 | Point-in-time wording fixed; strict-PIT bound beside the headline | **DONE** | Notebook cell 24 qualified print; REPORT §2/§4/§5 step 12/§8 |
| M3 | Cleaned importance story + sig>0-only AUCs (0.4944/0.6411) | **DONE** | REPORT §7.3; notebook cell 33; 65-A note item 2 |
| M4 | Target-definition reconciliation (20.74%/47,732 vs 35.67%/49,471) | **DONE** | Notebook cell 35; REPORT §3/§5 step 10/§6 (both year tables, as-filed medians) |
| M5 | Validation-based selection; re-crowning (LightGBM by CV/selection F1) | **DONE** | Notebook cells 32 (val-F1) + 39 (S1 crown LightGBM 0.6556); REPORT §7.1/§8/§10 S1 |
| M6 | Correct 65-A's inherited defects where they touch this project | **DONE** | REPORT §11 correction note (6 items, line numbers); 65-A files untouched |
| M7 | Per-group/per-year tables, F1 leading, first-time failure in abstract | **DONE** | Notebook cell 37; REPORT §2/§7.2 (full tables) |
| M8 | CIs + calibration/recalibration | **DONE** | Notebook cells 36, 38; REPORT §7.5/§7.6 (Wilson, bootstrap, in-fold CV, seeds, isotonic recalibration) |
| M9 | Figure set: corrected fig02, 300 dpi, missing figures added | **DONE** | Notebook cell 48; 10 PNGs at 300 dpi in `final/figures/`; REPORT §7/§12 |
| M10 | Rewrite all 28 overreaching sentences | **DONE** | REPORT throughout; §6 of this log |
| M11 | CSV provenance / 99 features / loader order / roundings | **DONE** | Notebook cell 49 (`results_summary.csv`, 12 rows, provenance); REPORT §5 steps 12/15, §7.1, §12 |
| M12 | Licence resolution + dataset URL + tool citations | **DONE** | Licence NOT STATED (re-checked 8 Dec 2026); dataset URL in §6/§11; Chen & Guestrin 2016 DOI verified; LightGBM cited by name/version only (Ke et al. 2017 not verified — no DOI asserted); starter-notebook claim dropped as unverified |

**MUST-FIX: 12/12 DONE. No MUST-FIX item is NOT DONE.**

## 8. SHOULD-FIX disposition — 8/9 DONE, 1 PARTIAL

| # | Item | Disposition | Evidence / reason |
|---|---|---|---|
| S1 | §15 validation redesign executed | **DONE** | Notebook cells 39 + 41; REPORT §10 S1; R2's condition met by execution, not promise |
| S2 | Validation-based ratio-pruning at 3 seeds | **DONE** | Notebook cell 40; REPORT §10 S2; neither arm adopted; 0.8015 retired as a test-measured artefact |
| S3 | Held-out-company split | **DONE** | Notebook cell 42; REPORT §10 S3 |
| S4 | Target-definition arms | **DONE** | Notebook cell 43; REPORT §10 S4 |
| S5 | Calibration + per-sector thresholds in the notebook | **DONE** | Notebook cells 38 + 44; REPORT §7.4/§7.6 |
| S6 | SHAP / permutation importance + per-group explanation | **DONE** | Notebook cell 45; REPORT §7.3; SHAP 0.54.1 available |
| S7 | Kaggle Code-tab live check | **PARTIAL** | No live browser for this subagent. Web search (8 Dec 2026) returns exactly one Kaggle notebook on the dataset — this project itself (zainmushtaq, published 2026-12-05); the dataset page's "Related Notebooks" section was empty in the fetched text (crawled 07:44 UTC). "First" stands as "first as far as search can establish". A live Code-tab check is still open and must be arranged by the parent before submission. |
| S8 | Characterise the 84,571 dropped rows | **DONE** | Notebook cell 46; REPORT §6/§10 S8 |
| S9 | Independent Beneish/Dechow recomputation | **DONE** | Notebook cell 47; REPORT §10 S9; reproduces 65-A 0.3987/0.4901 exactly |

**SHOULD-FIX: 8/9 DONE, 1 PARTIAL (S7 — live-browser check outstanding, by design of this subagent's tooling). No SHOULD-FIX item is NOT DONE.**

## 9. NICE-TO-HAVE — carried forward as future work (none attempted)

N1 8-K Item 4.02 validation; N2 sequence-model comparator; N3 later-cohort/external validation; N4 auditor/control features; N5 per-group recalibration; N6 Zavitsanos 2025 survey / Filfilan 2026 venue re-verification. All listed in REPORT §13 as future-work items 1–5 and 10. N1 is the gating item for the stretch venue (The Journal of Finance and Data Science).

## 10. CANNOT-FIX — disclosed in REPORT §13 (X1–X6 + D65-20)

X1 test set already spent on selection; X2 published 0.8627 cannot be un-published; X3 error/irregularity lump cannot be split; X4 first-time-restatement problem cannot be fixed from filing data; X5 single dataset/split, no external validation; X6 no market data. Each carries the Phase 11 §4.6 required disclosure wording in REPORT §13. D65-20 (gated-numerator "ratios") is disclosed alongside them, with the re-run on true ratios as future-work item 6.

## 11. Phase 4 open-items reconciliation (all closed by Phases 5+6, marked closed here with references)

| Phase 4 open item | Status | Closed by |
|---|---|---|
| PIT-test `n_missing_fin` | **CLOSED** | Phase 5+6 §6.4: `n_missing_fin` is PIT-clean — 0 of 138,673 rows change under the PIT filter (restated in REPORT §8 and notebook cell 24) |
| Per-year breakdown | **CLOSED** | Phase 9+10 §3.3/§12.3 and this phase's notebook cell 37 (per-year table 2023/2024/2025 + pooled 2023–2024, REPORT §7.2) |
| Repeated seeds | **CLOSED** | Phase 5+6 (XGBoost 5-seed stability) and this phase's notebook cell 36 (XGB 0.7919 ± 0.0010 over 5 seeds; LGBM seed-invariant) + cell 40 (S2 at 3 seeds) |
| Confidence intervals | **CLOSED** | Phase 9+10 §12 (Wilson + bootstrap CIs) and this phase's notebook cell 36 (Wilson per model, 1,000-resample bootstrap for XGB) + cell 49 (Wilson columns in `results_summary.csv`) |

## 12. Originals unchanged (md5)

- Pre-run: `final/pre_run_md5.txt` (6 files, created before the first run from the originals as they stood).
- Post-run: `final/post_run_md5.txt` (created after the delivered run). `md5sum -c pre_run_md5.txt` from `~/workspace/kaggle-original/65-sec-fundamentals/`: **6/6 OK**. Pre-run md5 == post-run md5 (diff empty).
- Values: `65-sec-fundamentals-original.ipynb` 7e5a7ed775cd129188668d913cea49b9; `github/65-sec-fundamentals-github.ipynb` 7e5a7ed775cd129188668d913cea49b9; `results_summary.csv` a0ea50e9de2ee44d2b26aeae0b338b80; `github/results_summary.csv` a0ea50e9de2ee44d2b26aeae0b338b80; `github/README.md` 1cb9de4e6154ac49ec323809fc580fe1; `github/REPORT.md` 91f3580d6e432541a7696bc20b0c1226.
- No original was modified, overwritten or deleted. Nothing was sent to Kaggle or GitHub.

## 13. Deliverables (all in `~/workspace/master-research-audit/working/65/final/`)

- `65-final.ipynb` — 50 code cells, 0 markdown, 0 comments, 0 docstrings, 0 errors, exec counts 1–50, 12 inline images; md5 `3f553b6f4b18226653ecec0b02180aa0`.
- `65-final.pre-exec.ipynb` — unexecuted build (build 2).
- `build_final.py`, `execute_final.py`, `exec_log.txt`, `exec_start_epoch.txt`, `exec_end_epoch.txt`, `cell_outputs.txt` (1,076 lines, all stored outputs).
- `results_summary.csv` — 12 rows, regenerated in-notebook, 4 dp, provenance + Wilson columns + `selected_by_validation` flag.
- `figures/fig01`–`fig10` — 10 PNGs at 300 dpi.
- `REPORT-corrected.md` — 78,857 bytes, 496 lines, 0 placeholders.
- `phase12_verification_log.md` — this file.
- `pre_run_md5.txt`, `post_run_md5.txt` — 6/6 OK, identical.

## 14. New verified findings (Phase 12)

1. **D65-20 — the "recomputed ratios" are gated numerators, not ratios** (see §2). Present in the original project and in 65-A; caught by no audit phase before Phase 12. All model numbers are for the as-built features; the fix (re-run on true ratios) is future work.
2. **S2 — the drop-ratios gain does not replicate under validation-based selection.** Test-measured 0.8015 (McNemar p = 1.3e-12) vs selection-set ratio-free F1 0.6477 against full 0.6550 — the 85-feature model is NOT adopted. The 0.8015 number is retired as a test-measured artefact.
3. **S3 — the headline is not inflated by panel overlap.** On companies never seen in training the model scores 0.8119, above the 0.7921 headline.
4. **S9 — Beneish/Dechow reproduce 65-A exactly** (0.3987 / 0.4901; complete-case 0.5005 / 0.4905), now as this audit's own measurement — with the D65-20 scaling caveat on GMI/LVGI/TATA.
5. **S1 — the validation redesign crowns LightGBM** (selection F1 0.6556 vs XGBoost 0.6545, a near-tie), and its primary headline is the strict-PIT refit: accuracy 0.6792, ROC-AUC 0.8031, F1 0.6536, with the final-status refit (0.7875 / 0.8489 / 0.7238) as the upper bound.
6. **S8 — the dropped 84,571 rows are the thinly reported filings** (84,492 carry only 1 of 24 financial columns; 99.9% lack a period start; exploratory restatement rate 0.0 vs 0.3418 kept). The modelled set is a selected subset.

---
*Phase 12 complete. R2's condition (S1 executed, not promised) is met; the consolidated MAJOR REVISION condition (all 12 MUST-FIX + S1) is met. The only outstanding SHOULD-FIX item is S7's live Code-tab check, which needs a live browser.*
