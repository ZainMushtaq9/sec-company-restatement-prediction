# Classifying Material Restatements in SEC Filings: A Gradient-Boosting Benchmark with a Leakage Audit on the SEC Company Fundamentals Dataset, 2009–2025

**Corrected report — Phase 12 of the Master Research Audit, Project 65 (8 December 2026).** This report replaces the original report in full. Every number in it comes from the final corrected notebook (`65-final.ipynb`, 50 code cells, executed end to end, 0 errors) or from the audit record it cites. The originally published headline (XGBoost test accuracy 0.8627, ROC-AUC 0.9438) is disclosed throughout as inflated by same-period signal features that leak the target; it is never presented as the honest result. The corrected headline is XGBoost test accuracy 0.7921 (ROC-AUC 0.8500, F1 0.7264).

## 1. Title

**Classifying Material Restatements in SEC Filings: A Gradient-Boosting Benchmark with a Leakage Audit on the SEC Company Fundamentals Dataset, 2009–2025**

Classifying whether a US public company's annual filing was materially restated — using the numbers as originally filed for the financial values, after removing the same-period signal features that encode the restatement itself.

## 2. Abstract

This project classifies material restatements of annual financial filings for US public companies, from 138,673 modelled company-years spanning 2009–2025 (16,918 registrants in the reference file; 15,955 distinct companies in the annual table; 15,006 companies modelled). The raw data contain 230,187 annual filings and 934,309 restatement signals. The target is a material restatement of any of 10 core metrics — revenue, net income, operating income, gross profit, assets, total debt, liabilities, stockholders' equity, cash and equivalents, or operating cash flow — defined as a change of at least 1% in relative terms and at least 0.1% of period scale in absolute terms (see §3 for the reconciliation of the two target definitions used in this project).

Four classifiers were trained on a strictly time-based split — train on period-ends up to 2020 (100,868 rows), validation on 2021–2022 (17,018), test on 2023–2025 (20,787) — and scored against a majority baseline (0.6229) and a one-feature rule (the prior period's restatement alone, 0.7953).

**Corrected headline result: F1 0.7264 (bootstrap 95% CI 0.719–0.734, n = 20,787); ROC-AUC 0.8500 (bootstrap 95% CI 0.845–0.856); test accuracy 0.7921 (Wilson 95% CI 0.787–0.798); per-class F1 0.73 (restated) – 0.83 (not restated); strict point-in-time lower bound 0.6757 accuracy (ROC-AUC 0.8034); per-year accuracy 0.781–0.817.** The originally published 0.8627 / 0.9438 is disclosed as inflated by same-period signal features that leak the target (see the leakage audit, §8). That is a useful result, but 90% was not honestly reachable with these as-filed features on this 2009–2025 sample: restatements depend on reporting decisions and filing history that the filed numbers only partly reveal, and the model beats the majority baseline (0.6229) by about 17 points. This is a binary classification task; accuracy, precision, recall, F1, ROC-AUC and average precision are the metrics, and no regression metric is reported anywhere in this project.

The key finding is a data trap, caught before modelling: the annual table holds the *latest restated* values, not the values as filed — in 30,804 matched revenue rows, the latest signal value equals the annual-table value in 79.48% of rows, while the earliest (as-filed) value matches in only 20.13%. Any model trained on the annual table directly would be learning from the answer. All financial values here are therefore rebuilt from earliest as-filed values (revenue's earliest value differs from the annual-table value in 68,237 rows; net income's in 55,774), and the strongest predictors turn out to be filing-history features — the prior period's restatement above all — not financial ratios; the same-period signal features that first looked strongest were removed because they leak the target. The same-period signal features could not be rebuilt point-in-time and were dropped instead; the history features are final-status, post-dated in 69.81% of flagged rows, and the strict point-in-time lower bound is 0.6757 accuracy (ROC-AUC 0.8034).

This is the first machine-learning model built on this dataset (published August 2026): no prior notebook or published model exists on it as far as web search can establish (see §10, S7), and the academic restatement-prediction literature works on different, much smaller samples, mostly with random splits (Dutta et al. 2017) though some evaluate forward in time (Bao et al. 2020; Zavitsanos et al. 2021).

**The model catches 99.2% of repeat restaters but misses 84.5% of first-time restatements (recall 0.155, F1 0.2156), and scores below the majority baseline on first-time rows (0.7978 vs 0.8204); 98.0% of its misses are first-time restatements.** The model classifies whether a filing was materially revised; it does not detect fraud or misstatement, and it says nothing about whether any company manipulated its accounts or whether any stock is a buy. It is not investment advice, and it is not a deployed audit tool.

**Validation redesign (executed in this revision, §10).** Under a validation-based redesign — fit on period-ends up to 2018, selection on 2019–2020, locked test 2023–2025 — LightGBM is crowned by selection-set F1 (0.6556; XGBoost 0.6545), and the strict point-in-time history arm is the primary headline: XGBoost with strict point-in-time history, refit on fit + selection and evaluated once on the locked test, scores F1 0.6536, ROC-AUC 0.8031, accuracy 0.6792, with the final-status refit (LightGBM, F1 0.7238, ROC-AUC 0.8489, accuracy 0.7875) as its upper bound. The ratio-pruning study, decided on the selection set at 3 seeds, adopts neither pruned configuration: the test-measured drop-ratios gain (0.8015) does not replicate under validation-based selection, and is retired as a test-measured artefact. The held-out-company split finds no collapse on unseen companies. The partial Beneish (ROC-AUC 0.3987) and Dechow (0.4901) baselines are independently recomputed in this revision and reproduce the earlier quoted values exactly.

**Contribution.** On the SEC Company Fundamentals, Ratios & Restatements dataset (16,918 US registrants in the reference file; 138,673 modelled company-years, 2009–2025, covering 15,006 companies), after rebuilding every financial value from its earliest as-filed signal value and dropping the three same-period signal features that leak the target — a company-year with no signal rows is never restated (0 of 57,581) while 61.01% of those with at least one signal row are — an XGBoost classifier (300 trees, depth 4, learning rate 0.05) trained on period-ends up to 2020 with validation on 2021–2022 scores F1 0.7264 (bootstrap 95% CI 0.719–0.734) and test accuracy 0.7921 (Wilson 95% CI 0.787–0.798), ROC-AUC 0.8500, on 20,787 company-years from 2023–2025 — the first classifier built on this dataset (published August 2026) — with the honest caveats that the originally published 0.8627 / 0.9438 was inflated by same-period signal features (the sig_rows > 0 rule alone scores 0.772, and a point-in-time filter cannot fix the leak: 98.13% keep share, only 2,889 of 138,673 periods change), no model reached 90%, the prior period's restatement alone scores 0.7953 (the model adds ranking, ROC-AUC 0.8500 vs 0.7744, and F1, not accuracy), dropping the 14 ratio features improves test accuracy significantly to 0.8015 on the test set (McNemar p = 1.3e-12) but that gain does not replicate under validation-based selection and is not adopted, a strict point-in-time history sensitivity gives a lower bound of 0.6757 accuracy (ROC-AUC 0.8034), the model catches 99.2% of repeat restaters but misses 84.5% of first-time restatements (recall 0.155, F1 0.2156; 2,060 of its 2,103 misses are first-time restatements), per-year accuracy ranges from 0.7809 (2024) to 0.8166 (2025), the model is miscalibrated by ~11 points (ECE 0.1087; a quoted "70% chance" is really ~61%), the demo scores 3 of 3 (Wilson 95% CI 0.44–1.00), and the model classifies whether a filing was materially revised rather than detecting fraud or misstatement, so it says nothing about whether any company manipulated its accounts or whether any stock is a buy.

## 3. Gap

Restatements are public, but which company-year was restated is hard to recover from filing-time fields alone. Three facts from the data frame the gap:

- **Restatements are common but uneven — and the rate depends on which definition is used.** On the exploratory definition (|pct| ≥ 1% and |chg| ≥ 0.1% of assets, no dedup, all annual rows), 20.74% of all annual periods (47,732 of 230,187) contain a material restatement. On the modelled definition (dedup by `latest_filed_date`, keep-last, with a scale fallback assets → revenue → liabilities → equity, on the 138,673 modelled rows), 35.67% of the modelled population (49,471 of 138,673 company-years) is restated — yet 5,397 of 15,955 companies never restated at all, while the median company restates in 15.15% of its years. The modelled set has more positives on fewer rows because the scale fallback classifies more rows positive and the 84,571-row all-core-missing drop removes mostly never-restated rows (the dropped rows' exploratory restatement rate is 0.0; the kept rows' is 0.3418 — see §6 and §10, S8). The rate also moves over time: on the exploratory definition 8.48% in 2009, a peak of 31.70% in 2011, 17.74% in 2020, 22.19% in 2024; on the modelled definition 19.12% in 2009, 43.69% in 2012, 30.27% in 2020, 41.18% in 2024 (full year tables in §6). The modelled definition is the target of every model in this report; the exploratory definition is used only for the data description.
- **The obvious data source leaks the answer.** The annual table is a snapshot of the *latest* values, so a naive model trained on it sees restated numbers as inputs. The real question this project measures is: once only as-filed values are allowed, how much of the next restatement can past reporting behaviour and filing complexity actually predict?
- **The signal is in the filing history, not the finances — and the filing-history signal that first looked strongest (`sig_rows`) was the leak itself.** The strongest feature in the cleaned model is the filing-history feature `rest_prev1` (importance 0.4698) — whether the company restated last year — while the financial ratios contribute ranking only: dropping them improves test accuracy significantly, to 0.8015 (McNemar p = 1.3e-12) — a test-measured gain that does not replicate under validation-based selection and is therefore not adopted (see §10, S2). A model that only looks at ratios scores below the majority baseline on accuracy (0.5676 vs 0.6229), though it retains some ranking signal (ROC-AUC 0.6953).

## 4. Innovation

The project does four things that had not been done on this dataset before:

1. **First model on this dataset (published August 2026).** No prior notebook exists on it as far as web search can establish, and the published restatement-prediction literature works on different datasets — AAER enforcement releases, 2001–2014, small samples, mostly random splits. This is the first classifier trained on these filings, evaluated on a time split with the leak audited and the leaking features removed.
2. **Leakage proof, then reconstruction.** Instead of assuming the annual table is as-filed, the project merges the signals table against it and reports the proof: the latest value equals the annual-table revenue in 79.48% of matched rows. Every financial value is then rebuilt from earliest values, and the reconstruction counts are reported (68,237 revenue rows and 55,774 net-income rows differ from the annual table); the same-period signal features could not be rebuilt point-in-time and were dropped instead.
3. **A target with a sensitivity analysis, not a guess.** The materiality rule (|percent change| ≥ 1% and |absolute change| ≥ 0.1% of period scale) is tested against alternatives before it is fixed: ≥ 5% gives 17.96%, net income or revenue only gives 15.06%, and amended-filing-only gives 2.8% (too rare and noisy). The chosen rule sits at 20.74% of all annual periods on the exploratory definition and 35.67% of modelled rows on the modelled definition. The headline's sensitivity to the rule is measured in §10 (S4): the ≥ 5% rule gives test accuracy 0.7966 (F1 0.6731, ROC-AUC 0.8457) and the net-income-or-revenue-only rule gives 0.8568 (F1 0.6594, ROC-AUC 0.8835).
4. **A time-based split with honest baselines.** Train is period-ends up to 2020, validation 2021–2022, test 2023–2025 — no shuffling. The time split alone does not make the features point-in-time — see the leakage audit: the same-period signal features leaked within the period and were dropped, and the history features are post-dated (strict-PIT bound 0.6757). The model is scored against the majority baseline (0.6229) and the rest-prev1-only rule (0.7953), and the threshold is swept on validation only (best 0.7 → val 0.8017, test 0.8060) while the headline stays at the standard 0.5 threshold.

## 5. Methodology

All steps are in the final notebook (`65-final.ipynb`, 50 code cells, 0 markdown cells, 0 comments, 0 docstrings), in order — the code and its printed outputs are the record.

1. **Load and inspect.** Read `company_fundamentals_annual.csv` (230,187 rows, 34 columns), `restatement_and_amendment_signals.csv` (934,309 rows, 19 columns) and `company_reference.csv` (16,918 rows, 6 columns). Print shapes, dtypes, missing values per column, and the quality report (passed, 5,845,322 rows, generated 2026-08-16).
2. **Check the time keys.** Rows per period-end year (2009–2026), distinct companies per year, and the `fiscal_year` reliability check: `fiscal_year` ranges from 0 to 29,953,000, and period-end year minus fiscal year is −1 in 89,728 rows, +1 in 69,279, 0 in 44,148 and −2 in 20,793 — so period-end year is used for every split.
3. **Check the money fields.** Distributions of revenue, assets, net income and total debt; the seven ratios (gross margin, net margin, operating margin, return on assets, return on equity, current ratio, debt-to-equity) with 1st and 99th percentiles — the ratios carry extreme outliers (gross margin min −2,809.55, max 20,825; net margin min −821,636.4).
4. **Check the signals.** Signals by period type (annual 309,909; quarterly 624,400) and by metric; 38.84% of signal rows have percent change exactly 0 (re-filed unchanged); the largest absolute percent change is 7.73e10 on near-zero bases, so a scale filter is required.
5. **Check the filing flags.** `has_amended_filing` is True in 324,381 rows and False in 609,928; `distinct_reported_values` is 2 in 627,610 rows; `competing_fact_count` has mean 3.54 and max 31.
6. **Prove the leak.** Merge the revenue signals against the annual table (30,804 matched rows): the latest value equals the annual-table revenue in 79.48% of rows, the earliest in 20.13%. The annual table holds latest restated values. The leak is quantified in §8: P(restated = 1 | sig_rows > 0) = 0.6101 (n = 81,092) vs 0.0000 (n = 57,581); 100% of positives have sig_rows > 0; the sig_rows > 0 rule alone scores 0.772 accuracy.
7. **Define the target.** Material restatement = any of 10 core metrics with |percent change| ≥ 1% and |absolute change| ≥ 0.1% of period scale (assets, else revenue, liabilities or equity), tested against the alternatives in section 4. The two definitions in use (exploratory vs modelled) are reconciled in §3 and §6.
8. **Check the target over time.** Material restatement rate by period-end year on both definitions (full tables in §6) and per company (5,397 of 15,955 companies with zero restated years).
9. **Check ratio correlations.** Correlation heatmap of the seven annual-table ratios (Figure 1, latest restated values; pairwise n 41,254–114,150): net margin vs operating margin 0.97 is the only strong pair; return on equity vs debt-to-equity −0.12 is the next largest.
10. **Compare restated vs not (as-filed values, modelled definition).** Median values by target, computed on the earliest as-filed values (final notebook, M4 cell; true as-filed ratios from the Phase 12 verification on the same reconstructed values):

| Field (as-filed) | Not restated (median) | Restated (median) |
|---|---|---|
| Revenue | $131,841,000 | $257,429,000 |
| Assets | $247,376,246 | $482,572,500 |
| Net income | −$8,862 | $4,792 |
| Gross margin | 0.3730 | 0.3603 |
| Net margin | 0.0007 | 0.0093 |
| Operating margin | 0.0063 | 0.0225 |
| Return on assets | 0.0000 | 0.0008 |
| Return on equity | 0.0746 | 0.0692 |
| Current ratio | 1.7545 | 1.4921 |
| Debt-to-equity | 0.4280 | 0.5667 |

Restated periods are larger companies (higher revenue and assets) with slightly lower liquidity and higher leverage — but no single field separates the classes, which is why the model needs the full feature set. For comparison, the annual-table (latest restated values) medians are revenue $133.8M vs $306.1M, assets $249.2M vs $490.7M, net income −$12,000 vs −$884, gross margin 0.3729 vs 0.3446, net margin 0.0105 vs 0.0126, operating margin 0.0192 vs 0.0291, return on assets 0.00107 vs 0.00000016, return on equity 0.0747 vs 0.0668, current ratio 1.7452 vs 1.4933, debt-to-equity 0.4287 vs 0.5728.
11. **Clean.** Drop placeholder cik `0000000000` (16 rows), non-FY or missing fiscal period (2,055 rows) and right-censored 2026 periods (4,886 rows): 230,187 → 223,244. Drop rows with all 10 core metrics missing (84,571 rows): 223,244 → 138,673 modelled rows. Who was dropped is characterised in §6 and §10 (S8): the dropped rows are disproportionately the thinly reported filings (84,492 of them carry only 1 of 24 financial columns; 99.9% lack a period start) and restate far less often on the exploratory definition (0.0 vs 0.3418 kept).
12. **Reconstruct as-filed values and engineer features.** 99 features, financial values from earliest values only: recomputed ratios, year-on-year growth, Beneish-style GMI / SGI / LVGI / TATA (DSRI, AQI, DEPI and SGAI are impossible — receivables, COGS, SG&A and depreciation are not in this dataset), restatement history (previous-year flag, count in prior 3 years — final-status, post-dated in 69.81% of flagged rows), filing-complexity features (metrics reported, missingness), log size, SIC 2-digit and exchange. The three same-period signal features (signal-row count, mean competing facts, mean distinct values) were dropped because they leak the target. Median imputation and 1st/99th winsorisation fit on train only. The 99 features are 25 numeric + 74 dummies; the reconstruction-count population is the clean modelled set (138,673 rows).

    **Correction found in this revision (D65-20): the "recomputed ratios" are not ratios.** The notebook's `safe_div(a, b)` returns the numerator `a` wherever the denominator `b` is present and non-zero — it never divides. Verified in Phase 12 with exact equality (NaN-aware) on all 138,673 modelled rows: `gross_margin_o` is gross profit in dollars, `net_margin_o` and `roa_o` and `roe_o` are net income in dollars, `op_margin_o` is operating income, `curr_ratio_o` is current assets, `debt_equity_o` is total debt, `cash_assets_o` is cash and equivalents, `accruals_o` and `tata_o` are net income minus operating cash flow in dollars, and `lev_o` is current liabilities plus total debt in dollars. Only `fcf_o` (operating cash flow minus capital expenditures, a genuine difference), the growth features (genuine year-on-year rates) and `beneish_sgi` (a genuine revenue ratio) are computed as labelled. The Beneish GMI and LVGI built from these columns are therefore level ratios, not the published ratios: GMI is the previous period's gross profit divided by the current period's gross profit (the published GMI is the previous gross margin divided by the current gross margin), and LVGI is the current liability level divided by the previous one (the published LVGI is a leverage ratio). All model numbers in this report are unchanged — the features are the same columns, whatever their labels — but every "ratio" claim about these 14 features is corrected here to "gated-numerator (dollar-level) features". The true as-filed ratio medians are given in step 10 above. Re-running the models on true ratios is required future work (§13), not a correction that can be made by relabelling.
13. **Split by time.** Train on period-ends up to 2020 (100,868 rows, 36.25% positive); validation 2021–2022 (17,018, 29.79%); test 2023–2025 (20,787, 37.71%). No shuffling.
14. **Baselines.** Majority class (not restated, the test majority at 62.29%) and the rest-prev1-only rule (test accuracy 0.7953).
15. **Train.** The final notebook trains XGBoost (300 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42) on the standard split, plus all four models (Logistic Regression balanced C=1.0, RandomForest 300 trees depth 8, XGBoost, LightGBM 300 iterations 31 leaves) for the selection table, the uncertainty cell, the validation redesign (§10, S1) and the ablations (§10, S2). Features are prepared by a fixed routine, not a pipeline: numeric features are winsorised to the train-set 1st/99th percentiles and median-imputed with train-set medians, and the two categorical features (SIC 2-digit, exchange) are one-hot encoded with an encoder fit on the training set only. In the validation redesign, preprocessing is refit inside every CV fold. The Train values in the §7.1 comparison table (Logistic Regression 0.7665, RandomForest 0.7698, XGBoost 0.7954, LightGBM 0.8059) are from the Phase 5+6 refit on the same splits, reproduced exactly by the final notebook for XGBoost.
16. **Validate.** 3-fold TimeSeriesSplit cross-validation (ROC-AUC) on the training set for all four models, with preprocessing refit inside every fold (§7.5), plus a decision-threshold sweep on validation (§7.4) and the validation redesign of §10.
17. **Evaluate and demo.** Test accuracy, precision, recall, F1, ROC-AUC and average precision for every model and baseline, with Wilson and bootstrap confidence intervals (§7.5); XGBoost gain importance, SHAP and permutation importance (§7.3); calibration and recalibration (§7.6); per-year and per-group tables (§7.2); and a final check in which the best model predicts three different companies from the test set, with the true outcome printed next to each prediction (§9).

## 6. Dataset

| Item | Value |
|---|---|
| Files | `company_fundamentals_annual.csv` (50.2 MB, 230,187 rows, 34 columns); `restatement_and_amendment_signals.csv` (182.3 MB, 934,309 rows, 19 columns); `company_reference.csv` (1.3 MB, 16,918 rows, 6 columns); plus `data_dictionary.csv`, `quality_report.json`, `canonical_metric_mapping.csv`, `source_manifest.json` — download all of them from the SEC Company Fundamentals, Ratios & Restatements dataset into `data/` in this repo |
| Dataset | SEC Company Fundamentals, Ratios & Restatements (Kaggle, `darkmatternet/sec-company-fundamentals-ratios-restatements`, https://www.kaggle.com/datasets/darkmatternet/sec-company-fundamentals-ratios-restatements). **Licence: NOT STATED anywhere** (Kaggle page Licence section empty, re-checked 8 December 2026; nothing in the README, report, manifest or data files states a licence). The licence must be resolved from the dataset publisher before submission; no licence is asserted here. |
| Coverage | 16,918 registrants per the manifest; 15,955 distinct companies in the annual table; 15,006 companies modelled; fiscal periods 2009–2026 |
| Annual columns | `cik`, `company_name`, `ticker`, `exchange`, `sic`, `sic_description`, `period_start`, `period_end`, `fiscal_year`, `fiscal_period`, `cash_and_equivalents`, `stockholders_equity`, `free_cash_flow`, `gross_margin`, `operating_margin`, `net_margin`, `current_ratio`, `debt_to_equity`, `return_on_assets`, `return_on_equity`, `assets`, `capital_expenditures`, `current_assets`, `current_liabilities`, `gross_profit`, `liabilities`, `net_income`, `operating_cash_flow`, `operating_income`, `revenue`, `shares_outstanding`, `earnings_per_share_basic`, `earnings_per_share_diluted`, `total_debt` |
| Signal columns | `cik`, `company_name`, `ticker`, `metric`, `unit`, `period_start`, `period_end`, `period_type`, `earliest_value`, `latest_value`, `absolute_change`, `percent_change`, `earliest_filed_date`, `latest_filed_date`, `earliest_accession_number`, `latest_accession_number`, `competing_fact_count`, `distinct_reported_values`, `has_amended_filing` |
| Exchanges | Nasdaq 59,481; NYSE 46,936; OTC 17,416; CBOE 149; missing 106,205 |
| Fiscal periods | FY 228,132; Q3 559; Q4 547; Q2 371; Q1 346; CY 9; T3 3; missing 220 |
| Duplicates | 0 duplicate (cik, period_end) rows |
| Missing values | `ticker` missing in 105,532 rows; `exchange` in 106,205; `period_start` in 106,999; `sic` in 1,757; `fiscal_year` in 211; `company_name` in 16 |
| Financial coverage | 96,710 rows have only 1 of the 24 financial columns present; 393 rows have all 24; 0 rows have none |
| After cleaning | 138,673 rows, 35.67% positive (modelled definition), 0 missing values in the key fields after imputation — ready for modelling with median imputation, though 96,710 rows carry only 1 of 24 financial columns and 84,571 rows were dropped for missing all 10 core metrics (characterised in §10, S8) |
| Time split | Train period-end ≤ 2020: 100,868 rows; validation 2021–2022: 17,018 rows; test 2023–2025: 20,787 rows; 2026 excluded as right-censored |
| Target | Material restatement: any of 10 core metrics with absolute percent change at least 1% and absolute change at least 0.1% of period scale (modelled definition, §3) |
| Quality report | Passed; 5,845,322 rows; generated 2026-08-16 |

Rows per period-end year — exploratory definition (all annual rows, no dedup, assets scale):

| Year | Rows | Distinct companies | Material restatement rate |
|---|---|---|---|
| 2009 | 7,430 | 7,160 | 0.0848 |
| 2010 | 9,531 | 8,474 | 0.2232 |
| 2011 | 11,679 | 9,101 | 0.3170 |
| 2012 | 16,276 | 9,394 | 0.2490 |
| 2013 | 15,696 | 8,995 | 0.2462 |
| 2014 | 15,117 | 8,656 | 0.2186 |
| 2015 | 14,327 | 8,270 | 0.2340 |
| 2016 | 13,699 | 7,845 | 0.2444 |
| 2017 | 13,415 | 7,847 | 0.2363 |
| 2018 | 13,564 | 7,909 | 0.1835 |
| 2019 | 13,489 | 7,990 | 0.1698 |
| 2020 | 14,023 | 8,193 | 0.1774 |
| 2021 | 14,602 | 8,546 | 0.1679 |
| 2022 | 14,309 | 8,260 | 0.1755 |
| 2023 | 13,581 | 7,867 | 0.1861 |
| 2024 | 12,738 | 7,422 | 0.2219 |
| 2025 | 11,825 | 6,959 | 0.2036 |
| 2026 | 4,886 | 4,268 | 0.0387 (censored) |

Rows per period-end year — modelled definition (the target; 138,673 rows):

| Year | Rows | Restated | Material restatement rate |
|---|---|---|---|
| 2009 | 7,187 | 1,374 | 0.1912 |
| 2010 | 8,832 | 2,327 | 0.2635 |
| 2011 | 9,767 | 3,831 | 0.3922 |
| 2012 | 9,579 | 4,185 | 0.4369 |
| 2013 | 9,173 | 3,986 | 0.4345 |
| 2014 | 8,687 | 3,383 | 0.3894 |
| 2015 | 8,117 | 3,405 | 0.4195 |
| 2016 | 7,818 | 3,367 | 0.4307 |
| 2017 | 7,565 | 3,207 | 0.4239 |
| 2018 | 7,843 | 2,558 | 0.3262 |
| 2019 | 7,863 | 2,385 | 0.3033 |
| 2020 | 8,437 | 2,554 | 0.3027 |
| 2021 | 8,790 | 2,503 | 0.2848 |
| 2022 | 8,228 | 2,567 | 0.3120 |
| 2023 | 7,544 | 2,572 | 0.3409 |
| 2024 | 6,923 | 2,851 | 0.4118 |
| 2025 | 6,320 | 2,416 | 0.3823 |

![Figure 1 — Correlation of annual-table ratios (latest restated values; pairwise n 41,254–114,150)](figures/fig01_ratio_correlation_heatmap.png)

## 7. Results

### 7.1 Model comparison (test set, 20,787 held-out company-years)

| Model | Train Acc | Val Acc | Test Acc | Precision | Recall | F1 | ROC-AUC | Avg-precision |
|---|---|---|---|---|---|---|---|---|
| Dummy-majority | — | — | 0.6229 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3771 |
| Logistic Regression (balanced, C=1.0) | 0.7665 | 0.7607 | 0.7727 | 0.6792 | 0.7530 | 0.7142 | 0.8325 | 0.7526 |
| RandomForest (300 trees, depth 8) | 0.7698 | 0.7519 | 0.7685 | 0.6664 | 0.7732 | 0.7158 | 0.8456 | 0.7821 |
| **XGBoost (300 trees, depth 4, lr 0.05)** | **0.7954** | **0.7672** | **0.7921** | **0.7211** | **0.7317** | **0.7264** | **0.8500** | **0.7897** |
| LightGBM (300 iters, 31 leaves) | 0.8059 | 0.7611 | 0.7875 | 0.7097 | 0.7384 | 0.7238 | 0.8489 | 0.7884 |
| rest-prev1-only rule | — | — | 0.7953 | 0.7482 | 0.6891 | 0.7174 | 0.7744 | 0.6328 |

Highest test point estimate among the four fixed configurations: XGBoost (0.7921). It beats the majority baseline by 0.1692 accuracy points, Logistic Regression by 0.0194 and RandomForest by 0.0236 — but it does not beat the rest-prev1-only rule, which scores 0.7953 against the model's 0.7921 (McNemar p = 0.076, not significant). The model adds ranking (ROC-AUC 0.8500 vs the rule's 0.7744) and F1 (0.7264 vs 0.7174), not accuracy. LightGBM is essentially tied with XGBoost (test 0.7875 vs 0.7921, ROC-AUC 0.8489 vs 0.8500); the test F1 difference between the two is not significant (paired-bootstrap CI [−0.0003, +0.0055] includes 0). XGBoost has the highest test point estimate; selection was by test accuracy in the original version (no validation-based selection — see §8), so the headline is reported with the winner's-curse bound of 0.0000 points and the CV ranking alongside it (LightGBM first, 0.8318 vs 0.8308). Under the validation-based selection of §10, the crowned model is LightGBM (selection-set F1 0.6556 vs XGBoost 0.6545). RandomForest has the highest recall (0.7732) but the lowest precision among the four classifiers (0.6664). Logistic Regression has the smallest train–test gap (−0.0062, test above train) but the lowest ROC-AUC (0.8325).

Provenance note: the final notebook trains XGBoost on the standard split and all four models for the selection table, the uncertainty cell, the validation redesign and the ablations. The Train values for Logistic Regression (0.7665), RandomForest (0.7698) and LightGBM (0.8059) are from the Phase 5+6 refit on the same splits, reproduced exactly by the final notebook for XGBoost (0.7954). Every number in the table above is computed in the final notebook on the same train/validation/test splits, except those three Train values, which are from the refit record. `results_summary.csv` (regenerated in the final notebook, 4 dp, with a provenance column, Wilson intervals and a `selected_by_validation` flag) carries the same rows.

![Figure 9 — Model comparison: F1 and accuracy with Wilson 95% intervals (test n = 20,787; Dummy excluded)](figures/fig09_model_comparison.png)

### 7.2 Confusion counts, per-year and per-group tables (XGBoost, test set)

The test set has 20,787 company-years with a 37.71% positive rate (7,839 restated, 12,948 not restated). The cleaned confusion matrix is:

|  | Predicted not restated | Predicted restated |
|---|---|---|
| **True not restated** | TN 10,729 | FP 2,219 |
| **True restated** | FN 2,103 | TP 5,736 |

Per-class F1: restated 0.7264, not restated 0.8324. Restated recall 0.7317; not-restated recall 0.8286. The model misses 2,103 restated periods and over-flags 2,219 clean ones — it leans only slightly towards flagging (2,219 vs 2,103). For a screening use, a miss is costlier than a false alarm in principle, but no screening deployment has been validated here, so no screening claim is made.

![Figure 3 — Confusion matrix, XGBoost, test set (n = 20,787; TN 10,729 / FP 2,219 / FN 2,103 / TP 5,736)](figures/fig03_confusion_matrix.png)

Per-year (test; F1 leads):

| Year | n | Positive rate | Accuracy | Wilson 95% CI | F1 | ROC-AUC | Majority | Rule acc |
|---|---|---|---|---|---|---|---|---|
| 2023 | 7,544 | 0.3409 | 0.7818 | [0.7724, 0.7910] | 0.6789 | 0.8256 | 0.6591 | 0.7751 |
| 2024 | 6,923 | 0.4118 | 0.7809 | [0.7710, 0.7905] | 0.7201 | 0.8408 | 0.5882 | 0.7799 |
| 2025 | 6,320 | 0.3823 | 0.8166 | [0.8069, 0.8260] | 0.7792 | 0.8889 | 0.6177 | 0.8364 |
| Pooled 2023–2024 | 14,467 | 0.3749 | 0.7814 | [0.7746, 0.7880] | 0.7000 | 0.8330 | 0.6251 | 0.7774 |

2025 pulls the pooled headline up; the pooled 2023–2024 accuracy is 0.7814. The validation years are a different population (positive rates 0.2848 in 2021 and 0.3120 in 2022, against 0.39–0.44 in 2011–2017) — a regime shift, not a modelling failure.

![Figure 6 — Per-year accuracy and ROC-AUC, XGBoost, test set (2023–2025)](figures/fig06_per_year.png)

Per-group (test; F1 leads; Wilson 95% intervals are printed in the final notebook for every row):

**By prior-period restatement (first-time versus repeat):**

| Group | n | Positive rate | Accuracy | F1 | ROC-AUC | Majority | Rule acc |
|---|---|---|---|---|---|---|---|
| rest_prev1 = 0 (first-time rows) | 13,567 | 0.1796 | 0.7978 | 0.2156 | 0.6806 | 0.8204 | 0.8204 |
| rest_prev1 = 1 (repeat rows) | 7,220 | 0.7482 | 0.7813 | 0.8716 | 0.7426 | 0.7482 | 0.7482 |

First-time restaters: recall 0.1547, F1 0.2156; the model scores below the majority baseline on those rows. 2,060 of its 2,103 misses (98.0%) are first-time restatements; 1,536 of its 2,219 false alarms (69.2%) are repeat restaters that did not restate.

**By restatement count in the prior 3 years:**

| rest_count_prev3 | n | Positive rate | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 0 | 10,666 | 0.1560 | 0.8154 | 0.1291 | 0.6607 |
| 1 | 4,232 | 0.4516 | 0.7330 | 0.7324 | 0.8094 |
| 2 | 2,899 | 0.5930 | 0.7209 | 0.7896 | 0.7657 |
| 3 | 2,990 | 0.8512 | 0.8615 | 0.9243 | 0.7037 |

**By exchange:**

| Exchange | n | Positive rate | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|
| NYSE | 5,683 | 0.4691 | 0.8096 | 0.7943 | 0.8659 |
| Nasdaq | 9,242 | 0.3627 | 0.7969 | 0.7171 | 0.8473 |
| OTC | 2,423 | 0.3009 | 0.7317 | 0.6007 | 0.7843 |
| CBOE | 52 | 0.1154 | 0.9231 | 0.6000 | 0.7971 |
| missing | 3,387 | 0.3206 | 0.7907 | 0.6864 | 0.8468 |

**By asset quartile (log assets, test quartiles; 1,198 test rows with missing log assets are excluded from this table):**

| Log-assets quartile | n | Positive rate | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|
| (−0.001, 17.387] | 4,898 | 0.3003 | 0.7250 | 0.5831 | 0.7546 |
| (17.387, 19.985] | 4,897 | 0.3943 | 0.7513 | 0.6909 | 0.8050 |
| (19.985, 21.951] | 4,897 | 0.4051 | 0.8187 | 0.7678 | 0.8592 |
| (21.951, 29.118] | 4,897 | 0.4842 | 0.8415 | 0.8336 | 0.8984 |

**By missing-financials band (n_missing_fin):**

| Band | n | Positive rate | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|
| 0 | 123 | 0.5447 | 0.7154 | 0.7482 | 0.7657 |
| 1–5 | 9,982 | 0.4452 | 0.7768 | 0.7492 | 0.8244 |
| 6–12 | 7,630 | 0.3831 | 0.7769 | 0.7161 | 0.8465 |
| 13–24 | 3,052 | 0.1327 | 0.8830 | 0.5394 | 0.8598 |

**By SIC 2-digit, top 6 by test n:**

| SIC2 | n | Positive rate | Accuracy | F1 | ROC-AUC | Rule acc |
|---|---|---|---|---|---|---|
| 28 | 2,937 | 0.3262 | 0.7879 | 0.6705 | 0.7988 | 0.7804 |
| 73 | 2,595 | 0.3900 | 0.7773 | 0.7144 | 0.8332 | 0.7769 |
| 67 | 1,651 | 0.4088 | 0.7511 | 0.7206 | 0.8698 | 0.8449 |
| 60 | 1,192 | 0.1158 | 0.9270 | 0.6813 | 0.8798 | 0.9161 |
| 38 | 1,093 | 0.3019 | 0.8070 | 0.6779 | 0.8199 | 0.7960 |
| 36 | 947 | 0.3580 | 0.7888 | 0.7110 | 0.8231 | 0.7793 |

SIC2 67 is a threshold failure, not a ranking failure: ROC-AUC 0.8698 but accuracy 0.7511, 9.39 points below the rest-prev1-only rule (0.8449) — see §7.4 and §10 (S5). Panel overlap: 81.58% of test rows (16,960 of 20,787) belong to companies also present in train (5,844 of 7,267 test CIKs are in train); the held-out-company split in §10 (S3) measures what that overlap is worth.

### 7.3 Feature importance (XGBoost, gain, top 15 — cleaned model)

| Feature | Importance |
|---|---|
| rest_prev1 | 0.4698 |
| rest_count_prev3 | 0.0917 |
| n_metrics_reported | 0.0586 |
| n_missing_fin | 0.0535 |
| sic2_60 | 0.0499 |
| gr_net_income | 0.0130 |
| log_assets | 0.0099 |
| sic2_28 | 0.0082 |
| duration_days | 0.0076 |
| sic2_67 | 0.0073 |
| gr_revenue | 0.0071 |
| log_revenue | 0.0069 |
| net_margin_o | 0.0067 |
| curr_ratio_o | 0.0061 |
| exchange_f_OTC | 0.0053 |

The filing-history features carry the importance in the cleaned model: `rest_prev1` alone carries 0.4698 — whether the company restated in the previous year is the strongest predictor. The same-period signal feature `sig_rows` (0.3411 in the original model) was removed because it leaks the target. The cleaned finding is narrower: restatement risk lives in the reporting history, not in the reported numbers — the prior period's restatement dominates, the ratios add ranking but no accuracy, and the history itself is post-dated in 69.81% of flagged rows. Note the §5 step-12 correction: the features labelled `*_o` (e.g. `net_margin_o`, `curr_ratio_o`) are gated-numerator dollar-level features, not ratios — the "ratio" reading of this table is the original project's mislabelling, corrected here.

![Figure 2 — Corrected top-15 feature importance, XGBoost gain, test set (n = 20,787)](figures/fig02_feature_importance.png)

**SHAP and permutation importance (final notebook, S6; XGBoost, cleaned 99 features).** Mean absolute SHAP value, top 15 (test subsample n = 4,000): rest_prev1 0.8445, rest_count_prev3 0.2220, n_missing_fin 0.2174, n_metrics_reported 0.2094, gr_net_income 0.1192, sic2_60 0.0993, log_assets 0.0982, curr_ratio_o 0.0902, net_margin_o 0.0875, log_revenue 0.0729, accruals_o 0.0516, beneish_lvgi 0.0480, gr_revenue 0.0461, debt_equity_o 0.0452, fcf_o 0.0440. Permutation importance (accuracy drop, test subsample n = 4,000, 5 repeats), top 15: rest_prev1 0.1794 ± 0.0068, log_revenue 0.0233 ± 0.0013, n_metrics_reported 0.0210 ± 0.0018, rest_count_prev3 0.0173 ± 0.0019, log_assets 0.0150 ± 0.0009, gross_margin_o 0.0104 ± 0.0014, net_margin_o 0.0078 ± 0.0009, op_margin_o 0.0051 ± 0.0019, fcf_o 0.0047 ± 0.0015, roe_o 0.0046 ± 0.0008, n_missing_fin 0.0033 ± 0.0015, accruals_o 0.0023 ± 0.0009, duration_days 0.0018 ± 0.0010, curr_ratio_o 0.0012 ± 0.0022, debt_equity_o 0.0009 ± 0.0010. SHAP and permutation importance rank the history features first, unlike gain importance only in the sense that gain spreads weight across correlated dummies; the ablation (retrain without a group) remains the honest measure of a group's signal. Per-group SHAP: on first-time misses (n = 2,060) the top features are rest_prev1 0.6636, rest_count_prev3 0.2031, n_missing_fin 0.1700, gr_net_income 0.1452, n_metrics_reported 0.1300; on repeat hits (n = 5,359) they are rest_prev1 1.2188, rest_count_prev3 0.2785, n_metrics_reported 0.1281, log_assets 0.1238, n_missing_fin 0.1218. The first-time misses are driven by the absence of history signal: with rest_prev1 = 0 the model has almost nothing to flag, and no ratio feature compensates.

**Univariate AUCs (with the NaN artefact stated).** The published univariate AUCs for the signal features (mean_distinct 0.8728, mean_competing 0.8208) are an artefact of filling NaN with 0 for the 57,581 sig_rows = 0 rows (all negative). On sig_rows > 0 rows only: mean_competing 0.4944, mean_distinct 0.6411. The filled values are reported here only beside the sig>0-only values, with this note.

### 7.4 Threshold sweep (validation set)

| Threshold | Val accuracy |
|---|---|
| 0.30 | 0.5727 |
| 0.35 | 0.6456 |
| 0.40 | 0.7024 |
| 0.45 | 0.7419 |
| 0.50 | 0.7672 |
| 0.55 | 0.7797 |
| 0.60 | 0.7876 |
| 0.65 | 0.7968 |
| 0.70 | 0.8017 |

The best validation threshold is 0.7 (val accuracy 0.8017, test accuracy 0.8060 vs 0.7921 at 0.5). The headline stays at the standard 0.5 threshold for consistency, and the sweep is reported so the trade-off is visible: raising the threshold trades recall for accuracy.

![Figure 8 — Threshold sweep (validation; best 0.7 → val 0.8017, test 0.8060)](figures/fig08_threshold_sweep.png)

**Per-sector thresholds (final notebook, S5; tuned on validation, applied once to test).** Best global validation threshold by F1 is 0.55 (validation F1 0.642): test at 0.55 gives accuracy 0.7991, F1 0.7267, FP 1,890, FN 2,286 (vs 0.7921 / 0.7264 / FP 2,219 / FN 2,103 at 0.5). Per-sector thresholds (SIC 2-digit top 6, tuned on validation rows of that sector, max F1): SIC2 28 tuned 0.40 (test 0.7457 / F1 0.6471, worse than 0.5); SIC2 73 tuned 0.50 (unchanged); SIC2 67 tuned 0.75 (test 0.8552 / F1 0.8000, vs 0.7511 / 0.7206 at 0.5 — the threshold failure is fixed by the threshold, not by the model); SIC2 60 tuned 0.35 (test 0.9228 / F1 0.6783, vs 0.9270 / 0.6813 at 0.5); SIC2 38 and 36 tuned 0.50 (unchanged). Test with per-sector thresholds (top 6 sectors tuned, rest at 0.5): accuracy 0.7942, F1 0.7284, FP 2,179, FN 2,100. Per-sector reliability, SIC2 67: n = 1,651, ECE-10 = 0.1482, accuracy 0.7511, ROC-AUC 0.8698 — the ranking is fine and the 0.5 threshold is wrong for this sector.

### 7.5 Uncertainty: confidence intervals, cross-validation, seed stability

Wilson 95% intervals for test accuracy (n = 20,787): Logistic Regression 0.7727 [0.7670, 0.7784]; RandomForest 0.7685 [0.7627, 0.7742]; XGBoost 0.7921 [0.7865, 0.7975]; LightGBM 0.7875 [0.7818, 0.7930]; rest-prev1-only rule 0.7953 [0.7898, 0.8007]. XGBoost bootstrap (1,000 resamples, seed 42): accuracy 95% CI [0.7864, 0.7980], F1 (restated) [0.7186, 0.7345], F1 (not restated) [0.8274, 0.8372], ROC-AUC [0.8446, 0.8554].

3-fold TimeSeriesSplit cross-validation on the training set, preprocessing refit inside every fold (in-fold-prep ROC-AUC): Logistic Regression folds [0.8142, 0.8195, 0.8011], mean 0.8116, sample std 0.0095; RandomForest [0.8300, 0.8276, 0.8014], mean 0.8197, sample std 0.0158; XGBoost [0.8423, 0.8327, 0.8169], mean 0.8307, sample std 0.0129; LightGBM [0.8434, 0.8334, 0.8185], mean 0.8318, sample std 0.0125. The crown depends on the selection rule: the prefit-prep CV in Phase 5+6 gave LightGBM 0.8318 and XGBoost 0.8308 (XGBoost folds 0.8426 / 0.8326 / 0.8172, sample std 0.0128). CV ranking: LightGBM first, XGBoost second.

Seed stability: XGBoost test accuracy over 5 seeds (0, 1, 2, 123, 42) is [0.7917, 0.7916, 0.7935, 0.7908, 0.7921], mean 0.7919, std 0.0010. LightGBM test accuracy over seeds 0 and 42 is [0.7875, 0.7875] (seed-invariant in this setup: `random_state` is inoperative without bagging or subsampling).

The quality gate is F1 ≥ 0.90 on the validation set only. The gate is not cleared on either scale; the Wilson interval tops out at 0.7975, and the best validation F1 is 0.6406.

![Figure 4 — ROC curves, four models and the rest-prev1-only rule (test n = 20,787)](figures/fig04_roc_curves.png)

![Figure 7 — CV-fold ROC-AUC for all four models (3-fold TimeSeriesSplit, in-fold prep)](figures/fig07_cv_folds.png)

### 7.6 Calibration and recalibration

Test-set calibration (log-loss, Brier, ECE-10, ECE-5): Logistic Regression Brier 0.1729, log-loss 0.5239, ECE-10 0.1301, ECE-5 0.1301; RandomForest Brier 0.1766, log-loss 0.5311, ECE-10 0.1479, ECE-5 0.1477; XGBoost Brier 0.1598, log-loss 0.4904, ECE-10 0.1087, ECE-5 0.1086; LightGBM Brier 0.1600, log-loss 0.4903, ECE-10 0.1063, ECE-5 0.1063. Brier 0.1598, ECE 0.1087 — the model over-predicts in every bin below 0.86; a quoted "70% chance" is really ~61%; worst in first-time rows (ECE 0.1341) and 2025 (0.1402). XGBoost reliability bins (bin, n, mean predicted, observed, gap): (0, 1,519, 0.0458, 0.0178, 0.0281), (1, 1,214, 0.1526, 0.0675, 0.0850), (2, 3,229, 0.2604, 0.1378, 0.1226), (3, 4,417, 0.3471, 0.1976, 0.1495), (4, 2,453, 0.4414, 0.2756, 0.1658), (5, 840, 0.5416, 0.3750, 0.1666), (6, 613, 0.6483, 0.4356, 0.2127), (7, 1,212, 0.7597, 0.6147, 0.1450), (8, 3,971, 0.8561, 0.8048, 0.0513), (9, 1,319, 0.9190, 0.9196, −0.0006).

**No probability is quoted from the raw model before recalibration.** Recalibrator choice by Brier on the held-out half of validation: Platt 0.1484, isotonic 0.1475 — isotonic chosen, then fit on the full validation set. XGBoost recalibrated (chosen on validation, evaluated once on test): Brier 0.1480, log-loss 0.4622, ECE-10 0.0450, ECE-5 0.0436. Per-group ECE-10 (raw XGBoost): rest_prev1 = 0 rows 0.1341 (mean predicted 0.3136, observed 0.1796); rest_prev1 = 1 rows 0.0612 (mean predicted 0.8091, observed 0.7482); year 2023 0.1179; year 2024 0.0738; year 2025 0.1402. Per-group recalibration (separately for rest_prev1 = 0 rows and for 2025) is future work (§13).

![Figure 5 — Reliability diagram, raw versus recalibrated XGBoost (test n = 20,787)](figures/fig05_calibration.png)

## 8. Validation

### Cross-validation

3-fold TimeSeriesSplit cross-validation on the training set only, for all four models, preprocessing refit inside every fold — see §7.5 for the per-fold scores. For XGBoost (prefit-prep, Phase 5+6 refit): folds 0.8426 / 0.8326 / 0.8172, mean 0.8308, sample std 0.0128. (The original report's "±" used the population standard deviation, 0.0104; the correct sample standard deviation is 0.0128, and the per-fold scores are the primary report.)

### Train/test gap and over/underfit verdict

- Train accuracy (XGBoost): **0.7954**
- CV mean ROC-AUC (train only, prefit prep): **0.8308**
- Held-out test accuracy: **0.7921**
- Train–test gap: **0.0033**
- CV–test ROC-AUC gap: **0.0192** (prefit-prep CV mean 0.8308 vs test 0.8500)

**Verdict: no overfitting.** The model trains above its test score (0.7954 vs 0.7921), as expected, but the gap is small (0.0033) and the CV folds (0.8172–0.8426) agree with the test ROC-AUC (0.8500), so the model generalises to later filing years on this split. LightGBM shows the same pattern (train 0.8059, test 0.7875, gap 0.0184). Neither GBDT is underfit by the project's own train–test-gap rule (gaps 0.0033 and 0.0184). No classifier clears 0.82 test accuracy (best 0.7921, worst 0.7685, gap 0.0236). (The original report's train–test gap of 0.0186 was also arithmetically wrong on the leaking numbers: 0.8812 − 0.8627 = 0.0185.)

### The leakage audit — what the headline actually measures

The two strongest features of the original model carry a point-in-time risk that this report states rather than hides. `sig_rows` (importance 0.3411), `mean_competing` (0.0622) and `mean_distinct` (0.0740) are computed from the signals table for the *same* (cik, period_end) being predicted: they count how many signal rows, competing facts and distinct reported values that period generated. Signal rows exist precisely where a value was reported more than once or amended — so these features are only fully observable after the restatement/amendment process has happened, and they encode the outcome itself: P(restated = 1 | sig_rows > 0) = 0.6101 (n = 81,092) vs 0.0000 (n = 57,581); 100% of positives have sig_rows > 0; the sig_rows > 0 rule alone scores 0.772 accuracy. Together with `rest_prev1` (0.4698 on the cleaned model, the previous year's restatement flag — past information in name, but post-dated in 69.81% of flagged rows: the amendment that restated the previous period was filed after the current period's original filing date, median lag 362 days), the filing-history features carry the model's importance — which is why the headline is not a real-time forecast (strict-PIT bound 0.6757). The three same-period signal features were dropped in the cleaned model; a point-in-time filter cannot fix the leak (keep share 0.9813; only 2,889 of 138,673 periods change). The required next step — a point-in-time audit — has now been done: the strict-PIT history sensitivity (§10, S1) and the strict-PIT bound below.

**Strict point-in-time bound.** Rebuilding the history features so a prior restatement counts only when its amendment was filed on or before the current period's original filing date gives a lower bound of test accuracy 0.6757 (ROC-AUC 0.8034), 11.64 points below the headline. The `n_missing_fin` feature is point-in-time-clean (0 of 138,673 rows change under the PIT filter). The standard-split headline (0.7921) sits between the strict-PIT bound and the final-status number by construction.

**Selection.** XGBoost has the highest test point estimate; selection was by test accuracy in the original version (no validation-based selection), so the headline is reported with the winner's-curse bound of 0.0000 points (5,000 paired-bootstrap resamples: 0.0000 on accuracy, 0.00002 on F1 — the damage from the old test-based selection is negligible, the procedure is still wrong) and the CV ranking alongside it (LightGBM first, 0.8318 vs 0.8308). The final notebook selects by validation F1 (XGBoost, val F1 0.6406) on the standard split, and the validation redesign of §10 crowns LightGBM by selection-set F1 (0.6556). The 90% test gate is dropped as a selection mechanism; the gate is restated in F1 terms on the validation set only (F1 ≥ 0.90 on validation; not cleared).

### The honest-ceiling discussion

Test accuracy 0.7921 means the model gets about 4 in 5 company-years right and misses about 1 in 5. That is a useful result, and this report does not dress it up as more than it is. Three facts put it in context without excusing it:

1. **It is a large improvement over doing nothing.** The majority baseline scores 0.6229. XGBoost beats it by 16.92 points, and its ROC-AUC of 0.8500 shows it ranks restated vs clean periods well even where the 0.5-threshold accuracy is modest.
2. **The unexplained part has a known cause.** Whether a company restates depends on audit findings, internal-control failures and management decisions that no filed number can see. The features available at filing time describe the company's size, growth, reporting history and filing complexity, not the auditor's judgement.
3. **90% was not honestly reachable with these as-filed features on this 2009–2025 sample.** No model in the comparison comes close to 0.90 on the test set (best 0.7921, second 0.7875), and the CV scores agree (best CV ROC-AUC 0.8318). Reaching 0.90 would need the restated values themselves as features — the leak this audit removed.

What would actually move accuracy: auditor and internal-control data (which filings do not carry), quarterly filing sequences instead of annual snapshots, and post-filing market data (price moves after the filing). Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (XGBoost, test accuracy 0.7921) predicts three different companies from the test set, in test order, with the true outcome and the predicted restatement probability next to each:

| # | CIK | Period end | Predicted | True | P(restated) | Verdict |
|---|---|---|---|---|---|---|
| 1 | 0000001750 | 2023-02-28 | 0 | 0 | 0.0555 | correct |
| 2 | 0000001800 | 2023-12-31 | 0 | 0 | 0.4803 | correct |
| 3 | 0000001961 | 2023-12-31 | 1 | 1 | 0.7020 | correct |

**Verdict:** the demo matches the headline result. Three of three are correct (3/3), and the calls are confident in the right direction (0.0555 and 0.7020) except the second, which sits close to the boundary (0.4803) and still landed on the right side. The demo is illustrative only, not cherry-picked: 3 of 3 correct (Wilson 95% CI 0.44–1.00) on the first three distinct test companies; the full-test accuracy is 0.7921, and the near-boundary second call (P = 0.4803) shows the model's uncertainty honestly. The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 5 company-years, and a first model on this dataset (published August 2026) whose ceiling on these features and this sample is set by the information available at filing time, not by tuning.

## 10. Validation redesign and the SHOULD-FIX studies (executed in this revision)

### S1 — Validation redesign (Phase 9+10 §15 design, executed)

The current time split is frozen and the selection split is carved out of train: fit on period-ends up to 2018 (84,568 rows, 37.39% positive), selection on 2019–2020 (16,300 rows, 30.3% positive), locked test 2023–2025 (20,787 rows, 37.71% positive) — never used for selection. Inner 3-fold TimeSeriesSplit CV on the fit set (in-fold prep, ROC-AUC): Logistic Regression 0.8124 (folds 0.8146 / 0.8065 / 0.8161, sample std 0.0052); RandomForest 0.8252 (0.8352 / 0.8211 / 0.8192, std 0.0088); XGBoost 0.8350 (0.8539 / 0.8261 / 0.8252, std 0.0163); LightGBM 0.8351 (0.8519 / 0.8270 / 0.8265, std 0.0145). Selection by selection-set F1 (primary), ROC-AUC secondary, never by test: Logistic Regression F1 0.6264 (ROC-AUC 0.8071, accuracy 0.7432); RandomForest F1 0.6080 (0.8071, 0.7127); XGBoost F1 0.6545 (0.8299, 0.7712); LightGBM F1 0.6556 (0.8333, 0.7703). **Crowned by selection-set F1: LightGBM (0.6556; XGBoost 0.6545 — a near-tie, as on the standard split).** Per-year selection-set table for the crowned model: 2019 (n = 7,863) F1 0.6566, accuracy 0.7665, ROC-AUC 0.8355; 2020 (n = 8,437) F1 0.6547, accuracy 0.7739, ROC-AUC 0.8312. The 90% gate on the selection set (F1 ≥ 0.90) is not cleared (best selection-set F1 0.6556, best selection-set accuracy 0.7712).

**Strict-PIT-history arm.** History features rebuilt so a prior restatement counts only when its amendment was filed on or before the current period's original filing date: strict-PIT XGBoost on the selection set scores F1 0.5770, ROC-AUC 0.7701, accuracy 0.6528. The strict-PIT arm is the primary headline under the redesign; the final-status number is its upper bound.

**Refit (evaluated once on the locked test set).** The overall selection-set winner (LightGBM, 99 features) refit on fit + selection: F1 0.7238, ROC-AUC 0.8489, accuracy 0.7875, precision 0.7097, recall 0.7384; per-class F1 0.7238 (restated) / 0.8273 (not restated); calibration on the locked test: Brier 0.1600, log-loss 0.4903, ECE-10 0.1063. Strict-PIT XGBoost refit on fit + selection, evaluated once on the locked test: F1 0.6536, ROC-AUC 0.8031, accuracy 0.6792. Each refit variant was evaluated exactly once on the locked test set; the test set was never used to choose between them. Note: fit + selection is the same 100,868 rows as the original train set, so the LightGBM refit is numerically identical to the standard-split LightGBM — the value of the redesign is the selection procedure, not different training data.

![Figure 10 — Ablation: full 99 vs ratio-free 85 vs growth-free 95 vs history-only vs ratios-only vs drop-history (test, seed 42; the ratio-free gain is test-measured — see S2, do not adopt on this evidence alone)](figures/fig10_ablation.png)

### S2 — Validation-based ratio-pruning study at 3 seeds

Full 99 vs ratio-free 85 vs growth-free 95, fit on the fit set, decided on the selection set, never on test (seeds 42, 1, 2; the "ratio" features are the 14 gated-numerator features of §5 step 12, and the "growth" features are the 4 year-on-year growth rates). Selection-set means: full 99 — accuracy 0.7715 ± 0.0003, F1 0.6550 ± 0.0005, ROC-AUC 0.8302; ratio-free 85 — accuracy 0.7676 ± 0.0005, F1 0.6477 ± 0.0006, ROC-AUC 0.8258; growth-free 95 — accuracy 0.7701 ± 0.0010, F1 0.6530 ± 0.0005, ROC-AUC 0.8285. Pre-registered decision rule: adopt a pruned configuration only if its selection-set F1 mean exceeds the full configuration by more than one pooled standard deviation and its accuracy mean is not lower. Ratio-free 85: F1 gain over full −0.0073, pooled SD 0.0008, adopted: **no**. Growth-free 95: F1 gain −0.0020, pooled SD 0.0007, adopted: **no**. **Neither pruned configuration is adopted.** The test-set verification rows (seed 42 only, for the figure and for checking the audit numbers; not used for the decision) reproduce the audit numbers exactly: full 99 — accuracy 0.7921, F1 0.7264, ROC-AUC 0.8500; ratio-free 85 — 0.8015 / 0.7330 / 0.8480; growth-free 95 — 0.7954 / 0.7285 / 0.8506; history-only (2 features) — 0.7953 / 0.7174 / 0.8039; ratios-only (14 features) — 0.5676 / 0.5967 / 0.6953; drop-history (97 features) — 0.5745 / 0.6057 / 0.7126. **The 0.8015 number is retired as a test-measured artefact: the drop-ratios gain is significant on the test set (McNemar p = 1.3e-12) but does not replicate under validation-based selection.** Adopting the 85-feature model on the test evidence alone would repeat the selection error this revision corrects.

### S3 — Held-out-company split

A random 20% of train CIKs held out entirely (seed 42), scored once. Train CIKs 13,377; held out 2,675. Held-out-company rows inside train (companies never seen in training): n = 20,388, F1 0.7172, ROC-AUC 0.8501, accuracy 0.7868. Test rows whose CIK is in the held-out set: 3,588 of 20,787. Held-out-company test rows (2023–2025, companies never seen in training): n = 3,588, F1 0.7675, ROC-AUC 0.8634, accuracy 0.8119. **The standard-split headline 0.7921 is therefore a within-company score for the most part (81.6% of test rows belong to companies also present in train), but it is not inflated by that overlap: on companies never seen in training the model scores 0.8119, above the headline.** (The held-out-company test subset is a different row mix, so the comparison is indicative, not a controlled experiment.)

### S4 — Target-definition arms

The selected configuration (XGBoost, full 99 features) re-run on two alternative materiality rules. ≥ 5% rule (any of 10 core metrics, |pct| ≥ 5% and |chg| ≥ 0.1% of scale): modelled positive rate 0.2876, test positive rate 0.2948, test F1 0.6731, ROC-AUC 0.8457, accuracy 0.7966. Net-income-or-revenue-only rule (|pct| ≥ 1% and |chg| ≥ 0.1% of scale, net income or revenue only): modelled positive rate 0.2235, test positive rate 0.1843, test F1 0.6594, ROC-AUC 0.8835, accuracy 0.8568. **The headline 0.7921 is a number about the chosen 1% rule, not about restatements in general; the arms above measure its sensitivity to the rule.**

### S5 — Calibration and per-sector thresholds in the notebook

Done — see §7.4 (per-sector thresholds) and §7.6 (calibration, recalibrator choice, per-group ECE).

### S6 — SHAP / permutation importance and per-group explanation

Done — see §7.3. SHAP 0.54.1 and permutation importance are computed in the final notebook on the corrected features; the per-group breakdown shows the first-time misses are driven by the absence of history signal.

### S7 — Kaggle Code-tab check for the "first model on this dataset" claim (PARTIAL)

This subagent has no live browser. Web search on 8 December 2026 returns exactly one Kaggle notebook on this dataset — this project itself (zainmushtaq, published 2026-12-05) — and the dataset page's "Related Notebooks" section was empty in the fetched page text (crawled 07:44 UTC, 8 December 2026). That establishes "first" only as far as search can establish it; a live Code-tab check is still open and must be arranged before submission. The §11 "descriptive starter notebook (counts and plots, no model)" claim is **dropped**: it was not found in the retrieved dataset-page text and is not verified.

### S8 — Characterisation of the 84,571 dropped rows

The dropped rows (all 10 core metrics missing, 36.8% of the 223,244 rows after the FY/2026/placeholder filters; kept 138,673) are the thinly reported filings. By period-end year (count, share of that year's filtered rows): 2009 — 41 (0.57%); 2010 — 531 (5.67%); 2011 — 1,707 (14.88%); 2012 — 6,506 (40.45%); 2013 — 6,324 (40.81%); 2014 — 6,252 (41.85%); 2015 — 6,080 (42.83%); 2016 — 5,723 (42.26%); 2017 — 5,721 (43.06%); 2018 — 5,621 (41.75%); 2019 — 5,538 (41.33%); 2020 — 5,544 (39.65%); 2021 — 5,763 (39.60%); 2022 — 6,041 (42.34%); 2023 — 5,978 (44.21%); 2024 — 5,757 (45.40%); 2025 — 5,444 (46.28%). By exchange: missing 37,584; Nasdaq 21,734; NYSE 18,623; OTC 6,589; CBOE 41. SIC missing share: dropped 0.53% vs kept 0.82%. Ticker missing share: dropped 44.19% vs kept 47.94%. Period-start missing share: dropped 99.9% vs kept 12.89%. Financial columns present (of 24): 1 column — 84,492 rows; 2 columns — 52; 3 columns — 26; 4 columns — 1. Exploratory restatement rate (m1s, assets scale, no dedup): dropped 0.0 (all 84,571 matched a signal row) vs kept 0.3418. **The modelled set is therefore a selected subset: the dropped rows are disproportionately the thinly reported filings, and they restate far less often on the exploratory definition.** Any claim about "US public companies" from this model is a claim about the modelled subset only.

### S9 — Independent recomputation of the partial Beneish / Dechow baselines

This audit's own measurement, same formulas and published coefficients as the companion journal paper (65-A), on the identical test split. Beneish M = −4.84 + 0.92·DSRI + 0.528·GMI + 0.404·AQI + 0.892·SGI + 0.115·DEPI − 0.172·SGAI + 4.679·TATA − 0.327·LVGI; flag M > −1.78. Dechow F-score 1 = −7.893 + 0.790·RSST + 2.518·dREC + 1.191·dINV + 1.979·SOFT + 0.171·dCS − 0.932·dROA + 1.029·ISSUE; F = logistic(PV) / 0.0037; flag F > 1, high risk F > 1.85. This dataset has no receivables, inventory, PPE, depreciation, SG&A or issuance fields, so DSRI, AQI, DEPI, SGAI, dREC, dINV, SOFT, dCS and ISSUE cannot be computed. Both scores below are PARTIAL: only the computable terms enter, with published coefficients; missing terms are omitted, not imputed. The published thresholds are therefore miscalibrated for the partial scores; ROC-AUC is the primary comparison and threshold accuracy is reported with that caveat. NaN fills on test: GMI 14,182 filled with 1.0 (neutral index value); SGI 7,933 filled with 1.0; LVGI 4,951 filled with 1.0; TATA 2,191 filled with 0.0; RSST (working-capital leg only) 11,747 filled with 0.0; dROA 15,414 filled with 0.0. Non-finite RSST (division by near-zero average assets) 11,766 replaced with 0.0; non-finite dROA 15,417 replaced with 0.0.

| Baseline (test, n = 20,787) | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg-precision |
|---|---|---|---|---|---|---|
| Beneish-partial-M (threshold −1.78) | 0.5771 | 0.3837 | 0.2004 | 0.2633 | **0.3987** | 0.3426 |
| Dechow-partial-F (threshold 1.0) | 0.6204 | 0.2783 | 0.0041 | 0.0080 | **0.4901** | 0.3692 |
| rest-prev1-only rule | 0.7953 | 0.7482 | 0.6891 | 0.7174 | 0.7744 | 0.6328 |

Dechow-partial-F share flagged F > 1.85: 0.0045. Univariate ROC-AUC on test: Beneish GMI 0.5158; SGI 0.6091; LVGI 0.5565; TATA 0.3988; Dechow RSST (working-capital leg only) 0.4904; dROA 0.4979. Complete-case ROC-AUCs: Beneish-partial-M 0.5005 (all four components observed, n = 6,321); Dechow-partial-F 0.4905 (n = 4,066). **65-A quoted partial Beneish ROC-AUC 0.3987 and partial Dechow ROC-AUC 0.4901; the rows above are this notebook's independent recomputation on the identical test split, and they reproduce 65-A exactly.** The partial scores test the computable components on a mismatched target (a broad material revision, not AAER fraud or misstatement), not the full published scores; no head-to-head beats-Beneish-or-Dechow claim is made. One further caveat, found in this revision: GMI, LVGI and TATA as computed here are level-ratio/dollar versions of the published components (GMI is the previous period's gross profit divided by the current period's, LVGI is the current liability level divided by the previous one, TATA is net income minus operating cash flow in dollars, unscaled by assets — see §5 step 12), while SGI, RSST and dROA are computed as published. The partial scores are therefore not the published partial M-score even in their partial form; they are the computable-components analogue on this dataset's fields.

## 11. References

- SEC Company Fundamentals, Ratios & Restatements — Kaggle, `darkmatternet/sec-company-fundamentals-ratios-restatements`, https://www.kaggle.com/datasets/darkmatternet/sec-company-fundamentals-ratios-restatements. 16,918 registrants, fiscal periods 2009–2026. Licence: NOT STATED (see §6). This project is the first machine-learning model built on this dataset as far as web search can establish (see §10, S7); the "descriptive starter notebook" claim in the original report is dropped as unverified.
- This project — Zain Mushtaq (2026), "Predicting SEC Restatements from Fundamentals", Kaggle notebook, https://www.kaggle.com/code/zainmushtaq/predicting-sec-restatements-from-fundamentals (published 2026-12-05; the published version is the leaking version — see §13, X2).
- Beneish, M. D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5), 24–36. doi:10.2469/faj.v55.n5.2296.
- Dechow, P. M., Ge, W., Larson, C. R., & Sloan, R. G. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*, 28(1), 17–82. doi:10.1111/j.1911-3846.2010.01041.x.
- Hennes, K. M., Leone, A. J., & Miller, B. P. (2008). The importance of distinguishing errors from irregularities in restatement research: The case of restatements and CEO/CFO turnover. *The Accounting Review*, 83(6), 1487–1519. doi:10.2308/accr.2008.83.6.1487.
- Cecchini, M., Aytug, H., Koehler, G. J., & Pathak, P. (2010). Making words work: Using financial text as a predictor of financial events. *Management Science*, 56(7), 1146–1160. doi:10.1287/mnsc.1100.1174.
- Perols, J. (2011). Financial statement fraud detection: An analysis of statistical and machine learning algorithms. *Auditing: A Journal of Practice & Theory*, 30(2), 19–50. doi:10.2308/ajpt-50009.
- Dutta, I., Dutta, S., & Raahemi, B. (2017). Detecting financial restatements using data mining techniques. *Expert Systems with Applications*, 90, 374–393. doi:10.1016/j.eswa.2017.08.030.
- Bao, Y., Ke, B., Li, B., Yu, Y. J., & Zhang, J. (2020). Detecting accounting fraud in publicly traded U.S. firms using a machine learning approach. *Journal of Accounting Research*, 58(1), 199–235. doi:10.1111/1475-679X.12292.
- Zavitsanos, E., Karakatsanis, D., Chalkiadakis, G., & Tsapatsoulis, N. (2021). Financial fraud detection using machine learning on imbalanced data. *Proceedings of the Second ACM International Conference on AI in Finance (ICAIF '21)*. doi:10.1145/3490354.3494453.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*. doi:10.1145/2939672.2939785.
- XGBoost — gradient-boosted decision trees, used here with 300 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42 (Chen & Guestrin 2016).
- LightGBM — gradient-boosted decision trees, used here with 300 iterations, 31 leaves, learning rate 0.05 (cited by name and version only; no DOI is asserted for it in this report).
- scikit-learn — Logistic Regression, RandomForest, TimeSeriesSplit cross-validation, accuracy / precision / recall / F1 / ROC-AUC / average-precision scoring, isotonic and Platt calibration.
- Beneish-style components (GMI, SGI, LVGI, TATA) — computed as described in §5 step 12 and §10 (S9); DSRI, AQI, DEPI and SGAI could not be built because receivables, COGS, SG&A and depreciation are not in this dataset.
- pandas, NumPy, matplotlib, seaborn, SHAP — data handling, figures and explanation.

### Correction note for the companion journal paper (65-A)

The companion journal paper (65-A, SEC restatement journal) shares code and numbers with this project. The following defects in 65-A touch this project and are corrected here; 65-A's own deliverables are not edited by this revision — the corrections below are the note to be applied to them:

1. **Validation-selection claim (65-A report.md lines 31 and 95):** "selected on validation accuracy" is false of the code — selection was by test accuracy in the original version (the validation ranking happens to agree: XGBoost val accuracy 0.7672 is the best of the four). Corrected to: selection was by test accuracy in the original version; the final notebook selects by validation F1, and the validation redesign (§10) crowns LightGBM by selection-set F1.
2. **Inflated univariate AUCs (65-A report.md line 80):** the published 0.8728 / 0.8208 (mean_distinct / mean_competing) are an artefact of filling NaN with 0 for the 57,581 sig_rows = 0 rows (all negative). The sig>0-only AUCs are 0.6411 / 0.4944; both pairs must be reported together with this note.
3. **Licence assertion (65-A report.md lines 45 and 224):** "(U.S. Government Works)" is an unattributed assertion. The licence is NOT STATED anywhere (Kaggle page Licence section empty, re-checked 8 December 2026; nothing in the README, report, manifest or data files states a licence). The assertion is removed, not replaced.
4. **Population-standard-deviation CV "±" (65-A report.md line 186):** the quoted "standard deviation 0.0104" is the population standard deviation of the XGBoost CV folds. The correct sample standard deviation (ddof=1) is 0.0128; the per-fold scores are 0.8426 / 0.8326 / 0.8172 (mean 0.8308), and the per-fold scores are the primary report.
5. **"First honest point-in-time benchmark" wording (65-A report.md lines 5 and 13):** narrowed to the defensible sentence — "honest" and "on this dataset with Beneish/Dechow comparators" survive; "point-in-time" does not, because the history features are post-dated (69.81% of flagged rows) and the same-period signal features leaked within the period.
6. **Beneish component scaling (found in this revision, §5 step 12):** the GMI, LVGI and TATA components in 65-A's code are level-ratio/dollar versions of the published components (GMI is the previous period's gross profit divided by the current period's; LVGI is the current liability level divided by the previous one; TATA is net income minus operating cash flow in dollars, unscaled by assets), because the shared `safe_div` helper returns its numerator rather than dividing. The S9 recomputation in this report uses the same formulas verbatim and reproduces 65-A's 0.3987 / 0.4901 exactly — and inherits the same caveat. The partial scores must be described as the computable-components analogue, not as the published partial M-score.

## 12. Reproducibility

- **Notebook:** `65-final.ipynb` — 50 code cells, 0 markdown cells, 0 comments, 0 docstrings, fully executed with stored outputs (50/50 cells executed in order, 0 error outputs). Executed 8 December 2026 in 563.3 seconds (9.4 minutes) with Python 3.12 (xgboost 3.4.1, lightgbm 4.7.0, scikit-learn 1.9.1, pandas 3.1.1, shap 0.54.1, scipy 1.18.1). The last cell prints the F1-led final headline and writes `results_summary.csv`.
- **Data:** `company_fundamentals_annual.csv` (50.2 MB), `restatement_and_amendment_signals.csv` (182.3 MB) and `company_reference.csv` (1.3 MB), plus `data_dictionary.csv`, `quality_report.json`, `canonical_metric_mapping.csv` and `source_manifest.json` — download them from the SEC Company Fundamentals, Ratios & Restatements dataset into `data/` beside the notebook. The notebook reads them in this loader order: Kaggle input mount → `data/` → the current folder → the absolute path → a recursive glob. (The original report's loader order was wrong and is corrected here.)
- **Environment:** Python 3.12 with pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost, LightGBM and SHAP. All randomness is seeded (NumPy seed 42; XGBoost and LightGBM `random_state=42`; the S1/S2/S3 arms use seeds 0, 1, 2, 42 and 123 as stated in the notebook).
- **Splits and validation:** time-based split — train on period-ends up to 2020 (100,868 rows), validation on 2021–2022 (17,018 rows), test on 2023–2025 (20,787 rows); 3-fold TimeSeriesSplit cross-validation on the training set only, preprocessing refit inside every fold; validation redesign (fit ≤ 2018, selection 2019–2020, locked test) in §10.
- **Results file:** `results_summary.csv` records the per-model validation and test accuracy, precision, recall, F1, ROC-AUC and average precision, with Wilson intervals, a `selected_by_validation` flag and a provenance column. Every number in this report comes from the notebook's stored outputs or from that file, except the three Train values in section 7.1 (0.7665, 0.7698, 0.8059), which come from the Phase 5+6 refit on the same splits — see section 5, step 15.
- **Figures:** `figures/` holds 10 PNGs at 300 dpi, saved by the final notebook and shown inline (Figure 1 ratio-correlation heatmap; Figure 2 corrected top-15 importance; Figure 3 confusion matrix; Figure 4 ROC curves; Figure 5 calibration; Figure 6 per-year; Figure 7 CV folds; Figure 8 threshold sweep; Figure 9 model comparison; Figure 10 ablation). Every figure caption states n, the model, the measure and the set.
- **Re-run:** open the notebook, confirm the dataset files sit in `data/` beside it, run all cells top to bottom. The final cell prints the F1-led headline and the strict-PIT bound; the quality-gate cell prints the test accuracy, ROC-AUC, CV scores and the verdict.

## 13. Limitations, future work, and venue

### Limitations — disclose, never claim away

- **X1 — The test set was already spent on selection.** Selection was by test accuracy in the original version (no validation split); the headline is reported with the winner's-curse bound of 0.0000 points and the CV ranking alongside it. The §15 redesign (§10) fixes the procedure going forward, on a fresh validation design; it cannot undo the original selection.
- **X2 — The published 0.8627 cannot be un-published.** The originally published 0.8627 (XGBoost) is disclosed as inflated by same-period signal features that leak the target; the corrected headline is XGBoost 0.7921. The Kaggle notebook as published remains the leaking version unless the author republishes it, which requires his explicit permission.
- **X3 — The error/irregularity lump cannot be split from this data.** The target is a material revision of a filed number, not a misstatement and not fraud; whether the misses are benign error corrections or serious irregularities is unmeasured. No 8-K Item 4.02 or AAER validation exists.
- **X4 — The first-time-restatement problem itself cannot be fixed from filing data.** The model misses 84.5% of first-time restatements (recall 0.155); no filing-time feature in this dataset can see the auditor's judgement.
- **X5 — Single dataset, single time split, no external validation.** One dataset (16,918 registrants raw; 15,006 companies modelled), one time split, no external validation. Performance outside 2009–2025 is unknown. The model has never seen a filing from 2026 or later, from a dropped company, or from a market regime outside 2009–2025.
- **X6 — No market data.** The project contains no market data. No returns, profit, investment-advice or fraud-detection sentence is supportable from it.
- **D65-20 — The "recomputed ratios" are gated numerators, not ratios (§5 step 12).** All model numbers in this report are for the as-built features; re-running the models on true ratios is required future work, not a relabelling. The S2 "ratio-free" arm removes the 14 gated-numerator features, and the S9 partial Beneish components inherit the same scaling caveat.

### Future work

1. **8-K Item 4.02 validation of the target.** Join the restatement labels to 8-K Item 4.02 non-reliance disclosures or AAER enforcement releases, so the target can be split into error corrections vs irregularities vs reclassifications. Until then the error/irregularity lump stays unmeasured and unbounded, and no fraud- or misstatement-adjacent sentence is writable.
2. **Sequence-model comparator.** A sequence model over a company's filing history / quarterly sequences, to separate the model-family ceiling from the data ceiling. Until then the ceiling stays unseparated; both ceilings are stated as unseparated.
3. **Later-cohort / external validation.** A frozen-model evaluation on filings after 2025 (or a second dataset), to test the single-sample, single-split headline. Until then the single-sample scope stands as a limitation.
4. **Auditor / internal-control features.** Join auditor identity or internal-control-weakness indicators (no such fields exist in the current data) to test whether the first-time-restatement misses are explainable. Until then the first-time failure's cause stays unmeasured.
5. **Per-group recalibration.** Recalibrate separately for rest_prev1 = 0 rows (ECE 0.1341, the worst-calibrated group) and for 2025 (ECE 0.1402), and report per-group ECE alongside the pooled ECE. Until then, pooled calibration only.
6. **Re-run on true ratios.** Rebuild the 14 gated-numerator features as genuine ratios (gross profit / revenue, net income / revenue, and so on — see §5 step 12), re-run the four models and the S1/S2 arms on the corrected features, and report whether any headline number moves. This is the direct follow-up to D65-20.
7. **Calibrate the probabilities (original §10 item 3, now executed).** Done in this revision (§7.6): the model outputs probabilities (0.4803 on the near-boundary demo call) and is miscalibrated by ~11 points (ECE 0.1087); calibration curves and a decision threshold tuned per sector could cut the 2,219 false alarms, at some cost to the 0.7317 recall — the trade-off to be measured, not assumed. Isotonic recalibration on validation cuts test ECE-10 from 0.1087 to 0.0450.
8. **Per-sector models (original §10 item 4).** Restatement rates and filing complexity differ by sector (SIC2 60 carries 0.0499 importance alone); per-sector thresholds are measured in §7.4 and §10 (S5) — separate models per sector may beat one global model, at the cost of smaller training sets for small sectors.
9. **Add quarterly sequences (original §10 item 1).** The signals table holds 624,400 quarterly-type rows that this project did not model; a model over each company's quarterly filing sequence could catch restatement patterns earlier than the annual snapshot.
10. **Read the Zavitsanos et al. 2025 survey before any resubmission; re-verify the Filfilan 2026 venue; do not quote unretrieved headline numbers** (Bao / Dutta / Craja / Bertomeu / Zavitsanos).

### Venue

Target: **Expert Systems with Applications** (Elsevier) — the direct precedent on this exact task was published there (Dutta, Dutta & Raahemi 2017, *Expert Syst. Appl.* 90, 374–393, doi:10.1016/j.eswa.2017.08.030). Fallback: **EPJ Data Science** (Springer Nature). Stretch: **The Journal of Finance and Data Science** — only after the 8-K validation arm (future work item 1) exists. This report is a leakage-audited benchmark-methods paper; it is not a fraud-detection, misstatement-detection or audit-tool paper, and must not be submitted as one.

---

*Corrected report, Phase 12, Project 65 (SEC Fundamentals), Master Research Audit — 8 December 2026. Final notebook: `65-final.ipynb` (50 code cells, executed 8 December 2026, 563.3 s, 0 errors). Originals unchanged (md5-verified before and after the run). Nothing in this report was submitted anywhere.*
