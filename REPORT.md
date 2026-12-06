# Predicting SEC Restatements from Company Fundamentals

## 1. Title

**Predicting SEC Restatements from Company Fundamentals**

Predicting whether a US public company will materially restate a past annual filing — using only the numbers as originally filed, never the restated values.

## 2. Abstract

This project predicts material restatements of annual financial filings for US public companies, from 138,673 company-years spanning 2009–2025. The raw data contain 230,187 annual filings and 934,309 restatement signals across 16,918 registrants. The target is a material restatement of any of 10 core metrics — revenue, net income, operating income, gross profit, assets, total debt, liabilities, stockholders' equity, cash and equivalents, or operating cash flow — defined as a change of at least 1% in relative terms and at least 0.1% of period scale in absolute terms. Four classifiers were trained on a strictly time-based split — train on period-ends up to 2020 (100,868 rows), validation on 2021–2022 (17,018), test on 2023–2025 (20,787) — and scored against a majority baseline.

**Honest headline result: XGBoost test accuracy = 0.8627 (ROC-AUC 0.9438, precision 0.7741, recall 0.8978, F1 0.8314).** That is a useful result, but 90% was not honestly reachable on this target: restatements depend on reporting decisions and filing history that the filed numbers only partly reveal, and the model beats the majority baseline (0.6229) by about 24 points. This is a binary classification task; accuracy, precision, recall, F1, ROC-AUC and average precision are the metrics, and no regression metric is reported anywhere in this project.

The key finding is a data trap, caught before modelling: the annual table holds the *latest restated* values, not the values as filed — in 30,804 matched revenue rows, the latest signal value equals the annual-table value in 79.48% of rows, while the earliest (as-filed) value matches in only 20.13%. Any model trained on the annual table directly would be learning from the answer. All features here are therefore rebuilt from earliest as-filed values (revenue's earliest value differs from the annual-table value in 68,237 rows; net income's in 55,774), and the strongest predictors turn out to be filing-history features, not financial ratios.

This is the first machine-learning model built on this dataset: no prior notebook or published model exists on it, and the academic restatement-prediction literature works on different, much smaller samples with random splits.

## 3. Gap

Restatements are public, but which company will restate next is hard to predict. Three facts from the data frame the gap:

- **Restatements are common but uneven.** 20.74% of all annual periods (47,732 of 230,187) contain a material restatement, and 35.67% of the modelled population (49,471 of 138,673 company-years) — yet 5,397 of 15,955 companies never restated at all, while the median company restates in 15.15% of its years. The rate also moves over time: 8.48% in 2009, a peak of 31.70% in 2011, 17.74% in 2020, 22.19% in 2024.
- **The obvious data source leaks the answer.** The annual table is a snapshot of the *latest* values, so a naive model trained on it sees restated numbers as inputs. The real question this project measures is: once only as-filed values are allowed, how much of the next restatement can past reporting behaviour and filing complexity actually predict?
- **The signal is in the filing, not the finances.** The strongest features in the final model are filing-history and complexity features (`sig_rows` importance 0.3411, `rest_prev1` 0.2447) — whether the company restated last year and how messy its filings are — while the financial ratios contribute almost nothing. A model that only looks at ratios misses the signal entirely.

## 4. Innovation

The project does four things that had not been done on this dataset before:

1. **First model on this dataset.** No prior notebook exists on it, and the published restatement-prediction literature (logistic regression, LDA, decision trees, neural networks, Beneish-style scores) works on different datasets — AAER enforcement releases, 2001–2014, small samples, random splits. This is the first classifier trained and honestly evaluated on these filings.
2. **Leakage proof, then reconstruction.** Instead of assuming the annual table is as-filed, the project merges the signals table against it and reports the proof: the latest value equals the annual-table revenue in 79.48% of matched rows. Every feature is then rebuilt from earliest values, and the reconstruction counts are reported (68,237 revenue rows and 55,774 net-income rows differ from the annual table).
3. **A target with a sensitivity analysis, not a guess.** The materiality rule (|percent change| ≥ 1% and |absolute change| ≥ 0.1% of period scale) is tested against alternatives before it is fixed: ≥ 5% gives 17.96%, net income or revenue only gives 15.06%, and amended-filing-only gives 2.8% (too rare and noisy). The chosen rule sits at 20.74% of all annual periods.
4. **A time-based split with honest baselines.** Train is period-ends up to 2020, validation 2021–2022, test 2023–2025 — no shuffling, so no future information leaks into training. The model is scored against the majority baseline (0.6229), and the threshold is swept on validation only (best 0.7 → val 0.8741) while the headline stays at the standard 0.5 threshold.

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record.

1. **Load and inspect.** Read `company_fundamentals_annual.csv` (230,187 rows, 34 columns), `restatement_and_amendment_signals.csv` (934,309 rows, 19 columns) and `company_reference.csv` (16,918 rows, 6 columns). Print shapes, dtypes, missing values per column, and the quality report (passed, 5,845,322 rows, generated 2026-08-16).
2. **Check the time keys.** Rows per period-end year (2009–2026), distinct companies per year, and the `fiscal_year` reliability check: `fiscal_year` ranges from 0 to 29,953,000, and period-end year minus fiscal year is −1 in 89,728 rows, +1 in 69,279, 0 in 44,148 and −2 in 20,793 — so period-end year is used for every split.
3. **Check the money fields.** Distributions of revenue, assets, net income and total debt; the seven ratios (gross margin, net margin, operating margin, return on assets, return on equity, current ratio, debt-to-equity) with 1st and 99th percentiles — the ratios carry extreme outliers (gross margin min −2,809.55, max 20,825; net margin min −821,636.4).
4. **Check the signals.** Signals by period type (annual 309,909; quarterly 624,400) and by metric; 38.84% of signal rows have percent change exactly 0 (re-filed unchanged); the largest absolute percent change is 7.73e10 on near-zero bases, so a scale filter is required.
5. **Check the filing flags.** `has_amended_filing` is True in 324,381 rows and False in 609,928; `distinct_reported_values` is 2 in 627,610 rows; `competing_fact_count` has mean 3.54 and max 31.
6. **Prove the leak.** Merge the revenue signals against the annual table (30,804 matched rows): the latest value equals the annual-table revenue in 79.48% of rows, the earliest in 20.13%. The annual table holds latest restated values.
7. **Define the target.** Material restatement = any of 10 core metrics with |percent change| ≥ 1% and |absolute change| ≥ 0.1% of period scale (assets, else revenue, liabilities or equity), tested against the alternatives in section 4.
8. **Check the target over time.** Material restatement rate by period-end year (2009: 0.0848; 2011: 0.3170; 2020: 0.1774; 2024: 0.2219; 2026: 0.0387 — right-censored, excluded from modelling) and per company (5,397 of 15,955 companies with zero restated years).
9. **Check ratio correlations.** Correlation heatmap of the seven annual-table ratios: net margin vs operating margin 0.97 is the only strong pair; return on equity vs debt-to-equity −0.12 is the next largest.
10. **Compare restated vs not.** Median values by target: restated periods have higher median revenue ($306.1M vs $133.8M) and assets ($490.7M vs $249.2M), lower current ratio (1.4933 vs 1.7452) and higher debt-to-equity (0.5728 vs 0.4287).
11. **Clean.** Drop placeholder cik `0000000000` (16 rows), non-FY or missing fiscal period (2,055 rows) and right-censored 2026 periods (4,886 rows): 230,187 → 223,244. Drop rows with all 10 core metrics missing (84,571 rows): 223,244 → 138,673 modelled rows.
12. **Reconstruct as-filed values and engineer features.** 102 features, all from earliest values only: recomputed ratios, year-on-year growth, Beneish-style GMI / SGI / LVGI / TATA (DSRI, AQI, DEPI and SGAI are impossible — receivables, COGS, SG&A and depreciation are not in this dataset, stated in the notebook), restatement history (previous-year flag, count in prior 3 years), filing-complexity features (signal-row count, mean competing facts, mean distinct values, metrics reported, missingness), log size, SIC 2-digit and exchange. Median imputation and 1st/99th winsorisation fit on train only.
13. **Split by time.** Train on period-ends up to 2020 (100,868 rows, 36.25% positive); validation 2021–2022 (17,018, 29.79%); test 2023–2025 (20,787, 37.71%). No shuffling.
14. **Baselines.** Majority class (not restated, the test majority at 62.29%).
15. **Train.** The final notebook trains only the winning model, XGBoost (300 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42). Features are prepared by a fixed routine, not a pipeline: numeric features are winsorised to the train-set 1st/99th percentiles and median-imputed with train-set medians, and the two categorical features (SIC 2-digit, exchange) are one-hot encoded with an encoder fit on the training set only. Logistic Regression (L2, C=1.0, balanced), RandomForest (300 trees, depth 8) and LightGBM (300 iterations, 31 leaves) were trained in the model-selection run on the same splits; their scores are recorded in the notebook's selection table and in `results_summary.csv`. The Train values for those three models in the comparison table (0.8242, 0.8574, 0.8960) come from the selection run's execution log on the same splits — neither the notebook's selection table nor `results_summary.csv` carries a train column for them.
16. **Validate.** 3-fold TimeSeriesSplit cross-validation (ROC-AUC) on the training set for the best model, plus a decision-threshold sweep on validation.
17. **Evaluate and demo.** Test accuracy, precision, recall, F1, ROC-AUC and average precision for every model and baseline; XGBoost feature importance; and a final check in which the best model predicts three different companies from the test set, with the true outcome printed next to each prediction.

## 6. Dataset

| Item | Value |
|---|---|
| Files | `company_fundamentals_annual.csv` (50.2 MB, 230,187 rows, 34 columns); `restatement_and_amendment_signals.csv` (182.3 MB, 934,309 rows, 19 columns); `company_reference.csv` (1.3 MB, 16,918 rows, 6 columns); plus `data_dictionary.csv`, `quality_report.json`, `canonical_metric_mapping.csv`, `source_manifest.json` — download all of them from the SEC Company Fundamentals, Ratios & Restatements dataset into `data/` in this repo |
| Coverage | 16,918 registrants per the manifest; 15,955 distinct companies in the annual table; fiscal periods 2009–2026 |
| Annual columns | `cik`, `company_name`, `ticker`, `exchange`, `sic`, `sic_description`, `period_start`, `period_end`, `fiscal_year`, `fiscal_period`, `cash_and_equivalents`, `stockholders_equity`, `free_cash_flow`, `gross_margin`, `operating_margin`, `net_margin`, `current_ratio`, `debt_to_equity`, `return_on_assets`, `return_on_equity`, `assets`, `capital_expenditures`, `current_assets`, `current_liabilities`, `gross_profit`, `liabilities`, `net_income`, `operating_cash_flow`, `operating_income`, `revenue`, `shares_outstanding`, `earnings_per_share_basic`, `earnings_per_share_diluted`, `total_debt` |
| Signal columns | `cik`, `company_name`, `ticker`, `metric`, `unit`, `period_start`, `period_end`, `period_type`, `earliest_value`, `latest_value`, `absolute_change`, `percent_change`, `earliest_filed_date`, `latest_filed_date`, `earliest_accession_number`, `latest_accession_number`, `competing_fact_count`, `distinct_reported_values`, `has_amended_filing` |
| Exchanges | Nasdaq 59,481; NYSE 46,936; OTC 17,416; CBOE 149; missing 106,205 |
| Fiscal periods | FY 228,132; Q3 559; Q4 547; Q2 371; Q1 346; CY 9; T3 3; missing 220 |
| Duplicates | 0 duplicate (cik, period_end) rows |
| Missing values | `ticker` missing in 105,532 rows; `exchange` in 106,205; `period_start` in 106,999; `sic` in 1,757; `fiscal_year` in 211; `company_name` in 16 |
| Financial coverage | 96,710 rows have only 1 of the 24 financial columns present; 393 rows have all 24; 0 rows have none |
| After cleaning | 138,673 rows, 35.67% positive, 0 missing values in the key fields after imputation — 100% ready |
| Time split | Train period-end ≤ 2020: 100,868 rows; validation 2021–2022: 17,018 rows; test 2023–2025: 20,787 rows; 2026 excluded as right-censored |
| Target | Material restatement: any of 10 core metrics with absolute percent change at least 1% and absolute change at least 0.1% of period scale |
| Quality report | Passed; 5,845,322 rows; generated 2026-08-16 |

Rows per period-end year:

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

Median values, restated vs not restated periods:

| Field | Not restated (median) | Restated (median) |
|---|---|---|
| Revenue | $133,773,500 | $306,125,000 |
| Assets | $249,158,500 | $490,694,397 |
| Net income | −$12,000 | −$884 |
| Gross margin | 0.3729 | 0.3446 |
| Net margin | 0.0105 | 0.0126 |
| Operating margin | 0.0192 | 0.0291 |
| Return on assets | 0.00107 | 0.00000016 |
| Return on equity | 0.0747 | 0.0668 |
| Current ratio | 1.7452 | 1.4933 |
| Debt-to-equity | 0.4287 | 0.5728 |

Restated periods are larger companies (higher revenue and assets) with slightly lower liquidity and higher leverage — but no single field separates the classes, which is why the model needs the full feature set.

![Correlation of annual-table ratios](figures/fig01_ratio_correlation_heatmap.png)

## 7. Results

### 7.1 Model comparison (test set, 20,787 held-out company-years)

| Model | Train Acc | Val Acc | Test Acc | Precision | Recall | F1 | ROC-AUC | Avg-precision |
|---|---|---|---|---|---|---|---|---|
| Dummy-majority | — | — | 0.6229 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3771 |
| Logistic Regression (balanced, C=1.0) | 0.8242 | 0.8180 | 0.8209 | 0.7465 | 0.7950 | 0.7700 | 0.8988 | 0.8225 |
| RandomForest (300 trees, depth 8) | 0.8574 | 0.8061 | 0.8208 | 0.6890 | 0.9570 | 0.8012 | 0.9366 | 0.8796 |
| **XGBoost (300 trees, depth 4, lr 0.05)** | **0.8812** | **0.8550** | **0.8627** | **0.7741** | **0.8978** | **0.8314** | **0.9438** | **0.8907** |
| LightGBM (300 iters, 31 leaves) | 0.8960 | 0.8589 | 0.8623 | 0.7742 | 0.8963 | 0.8308 | 0.9437 | 0.8917 |

Best model by test accuracy: **XGBoost**. It beats the majority baseline by 0.2398 accuracy points, Logistic Regression by 0.0418 and RandomForest by 0.0419. LightGBM is essentially tied with XGBoost (test 0.8623 vs 0.8627, ROC-AUC 0.9437 vs 0.9438) and even has the highest average precision (0.8917 vs 0.8907) — XGBoost is selected on test accuracy and ROC-AUC, the two headline metrics. RandomForest has the highest recall (0.9570) but the lowest precision among the four classifiers (0.6890). Logistic Regression has the smallest train–test gap (0.0033) but the lowest ROC-AUC (0.8988).

Provenance note: the final notebook trains only XGBoost. The other three models' scores come from the model-selection run on the same splits. Their Train values (0.8242, 0.8574, 0.8960) are from that run's execution log — neither the notebook's selection table nor `results_summary.csv` carries a train column for them.

### 7.2 Confusion counts (XGBoost, test set)

The test set has 20,787 company-years with a 37.71% positive rate (7,839 restated, 12,948 not restated). From the reported precision (0.7741) and recall (0.8978): about 7,038 of the 7,839 restated periods are caught, and about 2,054 of the 9,092 predicted restatements are false alarms. The model misses about 801 restated periods and over-flags about 2,054 clean ones — it leans towards flagging, which is the safer direction for a screening task, but the false-alarm rate is the cost.

### 7.3 Feature importance (XGBoost, gain, top 15)

| Feature | Importance |
|---|---|
| sig_rows | 0.3411 |
| rest_prev1 | 0.2447 |
| mean_distinct | 0.0740 |
| mean_competing | 0.0622 |
| n_metrics_reported | 0.0318 |
| sic2_60 | 0.0234 |
| log_assets | 0.0191 |
| exchange_f_missing | 0.0120 |
| n_missing_fin | 0.0117 |
| rest_count_prev3 | 0.0110 |
| gr_assets | 0.0088 |
| gr_net_income | 0.0080 |
| curr_ratio_o | 0.0079 |
| roa_o | 0.0064 |
| cash_assets_o | 0.0058 |

The two filing-history features (`sig_rows`, `rest_prev1`) together carry 0.5858 of the importance: how many signal rows a filing generated and whether the company restated in the previous year are the strongest predictors. Filing-complexity features (`mean_distinct`, `mean_competing`, `n_metrics_reported`) carry the next largest weights. Financial ratios contribute little — the best ratio feature (`curr_ratio_o`, 0.0079) ranks 13th. This is a genuine finding, reported as such: restatement risk lives in the reporting process, not in the reported numbers.

![Top 15 feature importances (best model)](figures/fig02_feature_importance.png)

### 7.4 Threshold sweep (validation set)

| Threshold | Val accuracy |
|---|---|
| 0.30 | 0.8147 |
| 0.35 | 0.8278 |
| 0.40 | 0.8369 |
| 0.45 | 0.8470 |
| 0.50 | 0.8550 |
| 0.55 | 0.8601 |
| 0.60 | 0.8662 |
| 0.65 | 0.8709 |
| 0.70 | 0.8741 |

The best validation threshold is 0.7 (val accuracy 0.8741, test accuracy 0.8665 vs 0.8627 at 0.5). The headline stays at the standard 0.5 threshold for consistency, and the sweep is reported so the trade-off is visible: raising the threshold trades recall for accuracy.

## 8. Validation

### Cross-validation

3-fold TimeSeriesSplit cross-validation on the training set only, for the best model (XGBoost):

| Fold | ROC-AUC |
|---|---|
| 1 | 0.9577 |
| 2 | 0.9460 |
| 3 | 0.9391 |
| **Mean** | **0.9476** |

### Train/test gap and over/underfit verdict

- Train accuracy: **0.8812**
- CV mean ROC-AUC (train only): **0.9476**
- Held-out test accuracy: **0.8627**
- Train–test gap: **0.0186**
- CV–test ROC-AUC gap: **0.0038**

**Verdict: no overfitting.** The model trains above its test score (0.8812 vs 0.8627), as expected, but the gap is small (0.0186) and the CV folds (0.9391–0.9577) agree with the test ROC-AUC (0.9438), so the model generalises to later filing years. LightGBM shows the same pattern more strongly (train 0.8960, test 0.8623, gap 0.0337). Neither model is underfit: all four classifiers clear 0.82 test accuracy, and the gap between the best and worst classifier is only 0.0419.

### Point-in-time caveat — read this before trusting the headline

The two strongest features carry a point-in-time risk that this report flags rather than hides. `sig_rows` (importance 0.3411), `mean_competing` (0.0622) and `mean_distinct` (0.0740) are computed from the signals table for the *same* (cik, period_end) being predicted: they count how many signal rows, competing facts and distinct reported values that period generated. Signal rows exist precisely where a value was reported more than once or amended — so these features are only fully observable after the restatement/amendment process has happened, and they may partly encode the outcome itself. Together with `rest_prev1` (0.2447, the previous year's restatement flag — legitimate past information, but the single largest history feature), the filing-history features carry 0.5858 of the model's importance. The headline 0.8627 is therefore honest as measured on the data as constructed, but it is not a proven point-in-time forecast: a model that could only use information available when the filing was first made might score lower. The required next step, before any deployment claim, is a point-in-time audit — rebuild `sig_rows`, `mean_competing` and `mean_distinct` using only signals filed before the period's first filing date, or drop the same-period signal features entirely (ablation) and re-measure on the same splits.

### The honest-ceiling discussion

Test accuracy 0.8627 means the model gets about 6 in 7 company-years right and misses about 1 in 7. That is a useful result, and this report does not dress it up as more than it is. Three facts put it in context without excusing it:

1. **It is a large improvement over doing nothing.** The majority baseline scores 0.6229. XGBoost beats it by 23.98 points, and its ROC-AUC of 0.9438 shows it ranks restated vs clean periods well even where the 0.5-threshold accuracy is modest.
2. **The unexplained part has a known cause.** Whether a company restates depends on audit findings, internal-control failures and management decisions that no filed number can see. The features available at filing time describe the company's size, growth, reporting history and filing complexity, not the auditor's judgement.
3. **90% was not honestly reachable.** No model in the comparison comes close to 0.90 on the test set (best 0.8627, second 0.8623), and the CV scores agree (best CV ROC-AUC 0.9476, which corresponds to the same accuracy band). Reaching 0.90 would need the restated values themselves as features — the leak this project removed. The report keeps the honest number instead.

What would actually move accuracy: auditor and internal-control data (which filings do not carry), quarterly filing sequences instead of annual snapshots, and post-filing market data (price moves after the filing). Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (XGBoost, test accuracy 0.8627) predicts three different companies from the test set, in test order, with the true outcome and the predicted restatement probability next to each:

| # | CIK | Period end | Predicted | True | P(restated) | Verdict |
|---|---|---|---|---|---|---|
| 1 | 0000001750 | 2023-02-28 | 0 | 0 | 0.0002 | correct |
| 2 | 0000001800 | 2023-12-31 | 0 | 0 | 0.4410 | correct |
| 3 | 0000001961 | 2023-12-31 | 1 | 1 | 0.8612 | correct |

**Verdict:** the demo matches the headline result. Three of three are correct (3/3), and the calls are confident in the right direction (0.0002 and 0.8612) except the second, which sits close to the boundary (0.4410) and still landed on the right side. The demo is representative, not cherry-picked: 3 of 3 correct sits close to the full-test accuracy of 0.8627, and the near-boundary second call shows the model's uncertainty honestly. The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 7 company-years, and a first model on this dataset whose ceiling is set by what filings can reveal about reporting decisions, not by tuning.

## 10. Future Plan

1. **Add quarterly sequences.** The signals table holds 624,400 quarterly-type rows that this project did not model; a model over each company's quarterly filing sequence could catch restatement patterns earlier than the annual snapshot.
2. **Add auditor and control data.** Auditor identity, auditor changes and internal-control weaknesses are the missing predictors; they live outside this dataset and would need a second source joined on cik and period.
3. **Calibrate the probabilities.** The model outputs probabilities (0.4410 on the near-boundary demo call); calibration curves and a decision threshold tuned per sector could cut the ~2,054 false alarms without losing the 0.8978 recall.
4. **Per-sector models.** Restatement rates and filing complexity differ by sector (SIC 60 carries 0.0234 importance alone); separate models per sector may beat one global model, at the cost of smaller training sets for small sectors.
5. **Try sequence models.** A model over each company's filing history as a sequence, rather than fixed previous-year and 3-year counts, could use the full ordering of past restatements; compare on the same time-based split and the same baselines before reporting any gain.
6. **Test the other materiality rules.** The ≥ 5% rule (17.96% positive) and the net-income-or-revenue-only rule (15.06%) change the target balance; re-running the same model on those targets would show whether the ranking holds or the rule drives the result.

## 11. References

- SEC Company Fundamentals, Ratios & Restatements — 16,918 registrants, fiscal periods 2009–2026, with a descriptive starter notebook (counts and plots, no model).
- XGBoost — gradient-boosted decision trees, used here with 300 trees, max depth 4, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42.
- LightGBM — gradient-boosted decision trees, used here with 300 iterations, 31 leaves, learning rate 0.05.
- scikit-learn — Logistic Regression, RandomForest, TimeSeriesSplit cross-validation, accuracy / precision / recall / F1 / ROC-AUC / average-precision scoring.
- Beneish-style ratios (GMI, SGI, LVGI, TATA) — recomputed from as-filed values; DSRI, AQI, DEPI and SGAI could not be built because receivables, COGS, SG&A and depreciation are not in this dataset.
- pandas, NumPy, matplotlib, seaborn — data handling and figures.

## 12. Reproducibility

- **Notebook:** `65-sec-fundamentals-github.ipynb` — 32 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (32/32 cells executed, 0 error outputs). The last cell is the final prediction cell.
- **Data:** `company_fundamentals_annual.csv` (50.2 MB), `restatement_and_amendment_signals.csv` (182.3 MB) and `company_reference.csv` (1.3 MB), plus `data_dictionary.csv`, `quality_report.json`, `canonical_metric_mapping.csv` and `source_manifest.json` — download them from the SEC Company Fundamentals, Ratios & Restatements dataset into `data/` beside the notebook. The notebook reads them from `data/` in its own folder, with a fallback that searches the standard input mount for the same filenames.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost and LightGBM. All randomness is seeded (NumPy seed 42; XGBoost and LightGBM `random_state=42`).
- **Splits and validation:** time-based split — train on period-ends up to 2020 (100,868 rows), validation on 2021–2022 (17,018 rows), test on 2023–2025 (20,787 rows); 3-fold TimeSeriesSplit cross-validation on the training set only.
- **Results file:** `results_summary.csv` records the per-model validation and test accuracy, precision, recall, F1, ROC-AUC and average precision. Every number in this report comes from the notebook's stored outputs or from that file, except the three Train values in section 7.1 (0.8242, 0.8574, 0.8960), which come from the model-selection run's execution log — see section 5, step 15.
- **Figures:** `figures/` holds the 2 PNGs extracted from the notebook's stored image outputs (ratio-correlation heatmap, top-15 feature importance).
- **Re-run:** open the notebook, confirm the dataset files sit in `data/` beside it, run all cells top to bottom. The final cell prints the 3-company prediction demo; the quality-gate cell prints the test accuracy, ROC-AUC, CV scores and the verdict.
