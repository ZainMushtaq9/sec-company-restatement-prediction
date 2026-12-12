# Predicting SEC Restatements from Company Fundamentals

Predicting whether a US public company will materially restate a past annual filing — from the numbers as originally filed, never from the restated values. 138,673 company-years from 2009–2025, a strictly time-based split, and gradient boosting on 102 features.

## Honest result

**XGBoost test accuracy = 0.8627 (n = 20,787), ROC-AUC 0.9438, precision 0.7741, recall 0.8978, F1 0.8314.** LightGBM is essentially tied (test 0.8623, ROC-AUC 0.9437). No model honestly reaches 90% test accuracy on this target: restatements depend on reporting decisions and filing history that the numbers only partly reveal. The model beats the majority baseline (0.6229) by about 24 points and the per-country-style comparator is not applicable here — the honest comparator is the majority baseline and the per-model table below.

| Model | Train | CV ROC-AUC | Val | Test | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Dummy-majority | — | — | — | 0.6229 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| LogisticRegression (balanced, C=1.0) | 0.8242 | — | 0.8180 | 0.8209 | 0.7465 | 0.7950 | 0.7700 | 0.8988 |
| RandomForest (300 trees, depth 8) | 0.8574 | — | 0.8061 | 0.8208 | 0.6890 | 0.9570 | 0.8012 | 0.9366 |
| **XGBoost (300 trees, depth 4, lr 0.05)** | **0.8812** | **0.9476** | **0.8550** | **0.8627** | **0.7741** | **0.8978** | **0.8314** | **0.9438** |
| LightGBM (300 iters, 31 leaves) | 0.8960 | — | 0.8589 | 0.8623 | 0.7742 | 0.8963 | 0.8308 | 0.9437 |

CV is 3-fold TimeSeriesSplit cross-validation on the training set only, for the best model (XGBoost): ROC-AUC folds 0.9577, 0.9460, 0.9391, mean 0.9476. Every model was scored on the same held-out test set (period-end 2023–2025, n = 20,787). The headline uses the standard 0.5 decision threshold; a threshold sweep on validation found 0.7 best (val accuracy 0.8741, test 0.8665) — the headline stays at 0.5 for consistency.

Provenance note: the final notebook trains only XGBoost. The other three models' scores come from the model-selection run on the same splits; their Train values (0.8242, 0.8574, 0.8960) are from that run's execution log, since neither the notebook's selection table nor `results_summary.csv` carries a train column for them.

## Final prediction demo

The best model predicts three different companies from the test set, in test order:

| # | CIK | Period end | Predicted | True | P(restated) | Verdict |
|---|---|---|---|---|---|---|
| 1 | 0000001750 | 2023-02-28 | 0 | 0 | 0.0002 | correct |
| 2 | 0000001800 | 2023-12-31 | 0 | 0 | 0.4410 | correct |
| 3 | 0000001961 | 2023-12-31 | 1 | 1 | 0.8612 | correct |

Demo: **3 of 3 correct**. The second call is the honest one to notice: P = 0.4410 is close to the boundary, and it still landed on the right side.

## What is in this repo

- `65-sec-fundamentals-github.ipynb` — the full notebook: 32 code cells, 0 markdown cells, fully executed with stored outputs. Load and inspect, EDA, leakage checks, target definition, cleaning, feature engineering from as-filed values, time-based split, model comparison, validation, and the final 3-sample prediction demo.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation (including the honest-ceiling discussion), prediction demo, future plan, references, reproducibility.
- `figures/` — 2 PNGs from the notebook's stored outputs.
- `results_summary.csv` — per-model validation and test accuracy, precision, recall, F1, ROC-AUC and average precision for all models tried during selection.
- `data/` — download the dataset files from the SEC Company Fundamentals, Ratios & Restatements dataset into `data/` (see How to run). The data files are not in this repo: the three main files total about 234 MB, far over the 25 MB web-upload limit.

## Figures

Correlation of the seven annual-table ratios — net margin and operating margin correlate at 0.97; everything else is near zero:

![Correlation of annual-table ratios](figures/fig01_ratio_correlation_heatmap.png)

Top 15 features by XGBoost gain — filing-history features dominate; financial ratios contribute little:

![Top 15 feature importances (best model)](figures/fig02_feature_importance.png)

Point-in-time caveat: the top features (`sig_rows`, `mean_competing`, `mean_distinct`) are computed from the signals table for the same company-year being predicted, so they may partly encode the outcome — see the flagged caveat in REPORT.md section 8 before treating 0.8627 as a point-in-time forecast.

## How to run

1. Download the dataset files from the SEC Company Fundamentals, Ratios & Restatements dataset and place them in `data/` in this repo: `company_fundamentals_annual.csv` (50.2 MB), `restatement_and_amendment_signals.csv` (182.3 MB), `company_reference.csv` (1.3 MB), plus `data_dictionary.csv`, `quality_report.json`, `canonical_metric_mapping.csv` and `source_manifest.json`.
2. Python 3 with pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost and LightGBM.
3. The notebook reads the files from `data/` (its own folder), with a fallback that searches the standard input mount for the same filenames.
4. Run all cells top to bottom. The quality-gate cell prints the test accuracy, ROC-AUC, CV scores and the verdict; the last cell prints the 3-sample prediction demo.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Sec Company Restatement Prediction](https://zainmushtaq9.github.io/projects/sec-company-restatement-prediction.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)
