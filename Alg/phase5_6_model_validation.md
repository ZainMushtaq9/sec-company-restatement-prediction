# Phases 5 + 6 — Model & Technology Audit and Training & Validation Verification — Project 65: SEC Fundamentals — Predicting SEC Restatements from Fundamentals

- **Project:** 65-sec-fundamentals (138,673 modelled company-years, 2009–2025; 16,918 registrants in the raw dataset)
- **Auditor:** Phases 5+6 worker (subagent), 8 Dec 2026
- **Inputs read:** `audit_logs/audit_log_65.md`, `working/65/phase2_dataset_audit.md`, `working/65/phase3_code_audit.md`, `working/65/65-corrected.ipynb` (all 35 cells re-read), `working/65/reexec_corr/65-corrected-executed.ipynb`, `working/65/reexec_corr/results_summary.csv`, `working/65/phase3_selection_check.json`, and the 65-A journal report + verification log at `backups/kaggle-original/65a-sec-restatement-journal/` (report.md, verification_log.md — used only as comparison targets for the 65-A numbers this phase re-checks, never as the source of a claimed number)
- **Environment:** `~/workspace/venv_nb/bin/python` — Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1 (same environment as the Phase 3 re-execution)
- **Method:** every number below was recomputed from the on-disk data in this pass. No notebook was re-executed as a notebook; the corrected notebook's cells 0–27 were executed in-process (script A, 9.5 s) to rebuild the cleaned matrices, and all four models were refit from those matrices with the exact hyperparameters of the corrected notebook. No project file was written. Pre/post-run md5s of the 6 original project files plus the corrected notebook and its executed copy are identical (`phase5_6_pre_run_md5.txt` vs `phase5_6_post_run_md5.txt` — diff empty).
- **Headline under audit (cleaned):** XGBoost test accuracy **0.7921** (n = 20,787), ROC-AUC **0.8500**, F1 **0.7264**; val 0.7672; train 0.7954; 3-fold TimeSeriesSplit CV ROC-AUC **0.8308**; demo 3/3. The leaking headline (XGBoost test 0.8627 / ROC-AUC 0.9438) is the Phase 2/3 finding, not the headline under audit here; it is quoted only beside the leak audit, per the standing rule.

## 0. What this phase verified, in one paragraph

The cleaned model comparison is arithmetically honest: an independent refit of all four models reproduces the Phase 3 corrected run **exactly — max abs delta 0.0000 on all 48 metric values** (4 models × val/test × 6 metrics, full precision), plus the CV folds, the threshold sweep, the top-15 importances and the demo. The `n_missing_fin` PIT test (the open item from Phase 2) is closed: the point-in-time rebuild changes **0 of 138,673 rows**. The strict-PIT-history refit reproduces 65-A's lower bound exactly (test 0.6757 / ROC-AUC 0.8034), and the 65-A 1,000-resample bootstrap CI for test accuracy reproduces exactly ([0.7864, 0.7980]). But three findings qualify the paper's conclusions: (1) **model selection uses the held-out test set** — the corrected notebook picks the best model by test accuracy, and the CV ranking would pick LightGBM (0.8318) over XGBoost (0.8308); (2) **the full cleaned model does not beat the one-feature rest-prev1-only rule on accuracy** — the rule scores 0.7953 on test (0.7885 on val) against the model's 0.7921 (0.7672), a difference that is not significant (McNemar p = 0.076; paired-bootstrap accuracy CI [−0.0067, +0.0002] includes 0); and (3) **the headline history feature is post-dated** — 69.81% of rest_prev1 = 1 flags were filed after the current period's original filing date, so the honest real-time lower bound is 0.6757, 11.6 points below the headline. New in this phase: Wilson 95% CIs for every model's test accuracy, bootstrap 95% CIs (10k resamples) for the headline metrics, a 5-seed stability analysis, McNemar + paired-bootstrap significance tests, a full XGBoost ablation (all 7 configs reproduce 65-A exactly), per-year and per-group breakdowns, and a calibration analysis (Brier 0.1598, ECE 0.1087 — the model over-predicts in every bin below 0.86).

---

# PHASE 5 — Model & Technology Audit

## 5.1 Is gradient boosting justified for this tabular problem?

**Verdict: justified; XGBoost/LightGBM are the right family, and the comparison is broad enough for the claim made — but "best model" means best at fixed, untuned settings only.**

Evidence:

| Comparator | Score on this dataset / split | What it means |
|---|---|---|
| XGBoost (kept) | **Test 0.7921 / ROC-AUC 0.8500 / CV 0.8308** | Best test accuracy and best test ROC-AUC of the four models; lead over LightGBM on accuracy is significant (McNemar p = 0.0002, §5.5) but the F1 lead is not, and CV ranks LightGBM first. |
| LightGBM | Test 0.7875 / ROC-AUC 0.8489 / **CV 0.8318 (highest)** | Statistically tied with XGBoost on F1 (paired-bootstrap CI includes 0); the CV winner. The two boosters form a tie at the top on ranking, split on accuracy. |
| RandomForest | Test 0.7685 / ROC-AUC 0.8456 | Clearly below the boosters on accuracy (−0.0236 vs XGBoost, McNemar p < 0.0001) despite a competitive ROC-AUC; depth-8/300-tree configuration. |
| LogisticRegression (balanced) | Test 0.7727 / ROC-AUC 0.8325 | Linear floor; below the boosters on every metric; useful as the interpretable baseline, not competitive. |
| rest-prev1-only rule (one feature, no training) | Test **0.7953** / ROC-AUC 0.7744 | Beats the full model on accuracy (not significantly) and on val accuracy by 2.13 points. The honest comparator the paper must lead with (§5.4). |
| History-only XGBoost (2 features) | Test 0.7953 / ROC-AUC 0.8039 | Identical accuracy to the rule; the other 97 features add ranking (ROC-AUC +0.0461) and F1 (+0.0090), not accuracy. |
| Partial Beneish M / Dechow F (65-A, published coefficients) | ROC-AUC 0.3987 / 0.4901 | No better than chance; the classic fraud scores do not transfer to broad material revisions. Quoted from 65-A (verification log 145/145 PASS); **not independently recomputed in this phase**. |

Tree ensembles are the correct family for 99 mixed tabular features (25 numeric + 74 one-hot dummies) with heavy missingness already imputed: no scaling sensitivity, fast on CPU, and they handle the dominant binary history features naturally. No neural/deep comparator is missing here in the way it was for Project 60 — this is a tabular panel task, not an image task, and no published deep model on this dataset is claimed. The technology gap is different: **no hyperparameter tuning was performed for any model** (all four use the pilot's fixed settings), so the comparison identifies the best of four fixed configurations, not the best achievable model (issue M5).

## 5.2 Model comparison table

Performance is the **independent refit in this phase** (§5.3), which equals the Phase 3 corrected run exactly. CV is 3-fold TimeSeriesSplit on train only (notebook method). Ranks are by test accuracy as the notebook ranks them; statistical significance is assessed in §5.5, not in this table.

| Model | Reason for Selection | Performance (test acc / F1 / ROC-AUC / CV) | Limitations | Final Decision |
|---|---|---|---|---|
| **XGBoost (300 trees, depth 4, lr 0.05, subsample 0.8, colsample 0.8, scale_pos_weight = train neg/pos) — KEPT** | Best test accuracy and best test ROC-AUC of the four; gradient boosting suited to 99 mixed tabular features; CPU-fast | **0.7921 / 0.7264 / 0.8500 / 0.8308** (train 0.7954, val 0.7672) | Lead over LightGBM on F1 is NOT significant (§5.5); CV ranks it second (0.8308 vs LightGBM 0.8318); selected on the test set (§6.2, check 1); does not beat the rest-prev1-only rule on accuracy (§5.4); history feature is post-dated (§6.4); calibration poor (§6.3) | **KEEP as the reported model, but downgrade "best" to "best test accuracy among the four fixed configurations".** The honest claim is the ranking edge (ROC-AUC 0.8500) and the F1 edge over the rule — not an accuracy edge. |
| LightGBM (300 iters, 31 leaves, lr 0.05, balanced) | Standard gradient-boosting comparator; strongest alternative in most tabular tasks | 0.7875 / 0.7238 / 0.8489 / **0.8318** (train 0.8059, val 0.7611) | **Highest CV of all models** — CV alone would select this model, not XGBoost; train–test gap 0.0184 (largest of the four); seed-invariant at these settings (m3) | **REJECT as kept model, RETAIN as the runner-up comparator and the CV counterfactual.** Its CV win is the cleanest evidence that test-based selection changed the outcome (§6.2, check 1). |
| LogisticRegression (balanced, C=1.0, scaled) | Linear baseline; the floor a non-linear model must clear | 0.7727 / 0.7142 / 0.8325 / CV not run (train 0.7665, val 0.7607) | Worst ROC-AUC of the four (−0.0175 vs XGBoost); test accuracy above its train accuracy (gap −0.0062) — the linear model underfits the history interaction | **REJECT as a model; RETAIN as the linear floor.** |
| RandomForest (300 trees, depth 8, min_samples_leaf 20, balanced_subsample) | Canonical tree-ensemble baseline | 0.7685 / 0.7158 / 0.8456 / CV not run (train 0.7698, val 0.7519) | Worst test accuracy of the four; worst val accuracy (0.7519); significantly below XGBoost (McNemar p < 0.0001) | **REJECT.** |

## 5.3 Independent refit of all four models (script A)

The corrected notebook's cells 0–27 were executed in-process (same code, same order, 9.5 s), rebuilding X_train (100,868 × 99), X_val (17,018 × 99), X_test (20,787 × 99) with the stored split and class shares, and then all four models were refit with the exact hyperparameters of the corrected notebook (seed 42 throughout). **Every number reproduces the Phase 3 corrected run exactly: max abs delta 0.0000 across all 48 metric values** (4 models × val/test × 6 metrics, full precision, `phase5_6_refit.json`), and train accuracies match at 4 dp (LR 0.7665, RF 0.7698, XGB 0.7954, LGBM 0.8059; refit-vs-run deltas ≤ 4.3e-05, i.e. rounding at the 4th decimal). The CV folds, threshold sweep, top-15 importances and demo also reproduce exactly (see §6.3, §5.6, §6.5).

Rankings from the refit: by **test accuracy** — XGBoost 0.7921 > LightGBM 0.7875 > LR 0.7727 > RF 0.7685. By **val accuracy** — XGBoost 0.7672 > LightGBM 0.7611 > LR 0.7607 > RF 0.7519 (same order). By **CV ROC-AUC** (only the two boosters run) — LightGBM 0.8318 > XGBoost 0.8308. By **test ROC-AUC** — XGBoost 0.8500 > LightGBM 0.8489 > RF 0.8456 > LR 0.8325. By **test F1** — XGBoost 0.7264 > LightGBM 0.7238 > RF 0.7158 > LR 0.7142. The test and val rankings agree; the CV ranking disagrees at the top — that disagreement is the substance of issue M1 (§6.2, check 1).

## 5.4 Baselines — the final model beats most, but not the one-feature rule

| Baseline | Test accuracy | Test ROC-AUC | Test F1 | Margin vs XGBoost (0.7921) |
|---|---|---|---|---|
| Dummy-majority (always 0) | **0.6229** | 0.5000 | 0.0000 | +0.1692 |
| sig_rows > 0 rule (LEAKING — Phase 2) | **0.7632** | 0.8099 | 0.7610 | +0.0289 acc / +0.0401 ROC-AUC |
| **rest-prev1-only rule (predict 1 iff prior year restated)** | **0.7953** | 0.7744 | 0.7174 | **−0.0032 acc** / +0.0756 ROC-AUC / +0.0090 F1 |
| History-only XGBoost (rest_prev1 + rest_count_prev3) | **0.7953** | 0.8039 | 0.7174 | −0.0032 acc / +0.0461 ROC-AUC |
| Partial Beneish M-score (65-A) | 0.5771 | 0.3987 | 0.3426 | +0.2150 |
| Partial Dechow F-score (65-A) | 0.6204 | 0.4901 | — | +0.1717 |

The rest-prev1-only rule is the finding that matters: on test it scores accuracy **0.7953** (precision 0.7482, recall 0.6891, F1 0.7174, ROC-AUC 0.7744, avg precision 0.6328) — **above the full XGBoost model at 0.7921**, reproducing 65-A's six numbers exactly. On val it is further ahead: rule 0.7885 vs XGBoost 0.7672 (+0.0213); on train, rule 0.7705 vs XGBoost 0.7954 (the model only wins on train). Per year, the rule beats the model on accuracy in both val years (2021: 0.7827 vs 0.7543; 2022: 0.7946 vs 0.7810) and in test 2025 (0.8364 vs 0.8166), and is essentially tied in test 2024 (0.7799 vs 0.7809); the model wins only in test 2023 (0.7818 vs 0.7751). The difference is **not significant** (§5.5: McNemar p = 0.076; paired-bootstrap accuracy CI includes 0), so the honest statement is a tie on accuracy — but a tie against a one-feature rule is itself the result. The full model's real edge is ranking (ROC-AUC 0.8500 vs 0.7744) and F1 (+0.0090, paired-bootstrap CI [0.0047, 0.0133] excludes 0) and recall (0.7317 vs 0.6891). The leaking sig_rows rule (0.7632, recall 1.0000 by construction — every positive has sig_rows > 0) is shown only to size the leak: the cleaned model beats it by just 2.89 points of accuracy. The Beneish/Dechow values are 65-A's (verification log 145/145 PASS) and were **not independently recomputed in this phase**; they are quoted as 65-A-verified, not as this audit's measurements.

## 5.5 Is the kept model's lead real? (McNemar + paired bootstrap)

Test-set predictions from the independent refit (script A) and paired bootstrap (script B, 10k resamples, seed 7):

| Comparison (XGBoost vs) | Test-acc diff | McNemar exact p (n=20,787) | F1 diff | Paired-bootstrap 95% CI |
|---|---|---|---|---|
| LightGBM | +0.0046 | **0.0002** (273 vs 369 discordant) | +0.0026 | acc **[+0.0022, +0.0069] — excludes 0**; F1 [−0.0003, +0.0055] — includes 0 |
| RandomForest | +0.0236 | < 0.0001 (906 vs 1,396) | +0.0106 | not computed (McNemar already decisive) |
| LogisticRegression | +0.0194 | < 0.0001 (956 vs 1,358) | +0.0122 | not computed |
| rest-prev1-only rule | −0.0032 | 0.0761 (726 vs 659) — ns | +0.0090 | acc [−0.0067, +0.0002] — includes 0; F1 **[+0.0047, +0.0133] — excludes 0** |

**Reading:** XGBoost is significantly better than LightGBM on test *accuracy* (p = 0.0002; the paired-bootstrap accuracy CI excludes 0), but **not on F1** (CI includes 0), and **not better than LightGBM on CV** (0.8308 vs 0.8318). It is decisively better than RF and LR on accuracy. Against the rest-prev1-only rule it is statistically tied on accuracy (p = 0.076) while significantly better on F1. The seed range for XGBoost test accuracy (0.0027, §5.7) is smaller than the XGBoost–LightGBM gap (0.0046) but of the same order — the accuracy lead is real but small. The paper may claim "best test accuracy among the four fixed configurations" and "best ROC-AUC", but must not claim XGBoost is demonstrated superior to LightGBM overall, and must not claim any accuracy edge over the history rule.

## 5.6 Feature-group ablation (script B, XGB refits)

XGBoost (seed 42), same protocol as the notebook; full 99-feature reference: test 0.7921, ROC-AUC 0.8500, F1 0.7264. Groups per 65-A: history = {rest_prev1, rest_count_prev3} (2); ratios = 14 ratio/Beneish/TATA features; growth = 4 gr_* features; size-sector = {log_assets, log_revenue} + 72 sic2/exchange dummies. **Every ablation number reproduces 65-A exactly.**

| Config | k | Test acc | ROC-AUC | F1 | Δ acc vs full |
|---|---|---|---|---|---|
| Full cleaned set | 99 | 0.7921 | 0.8500 | 0.7264 | — |
| Drop history | 97 | **0.5745** | 0.7126 | 0.6057 | **−0.2176** |
| Drop ratios | 85 | **0.8015** | 0.8480 | 0.7330 | **+0.0094** |
| Drop size-sector | 23 | 0.7917 | 0.8468 | 0.7270 | −0.0004 |
| Drop growth | 95 | 0.7954 | 0.8506 | 0.7285 | +0.0033 |
| History only | 2 | 0.7953 | 0.8039 | 0.7174 | +0.0032 |
| Ratios only | 14 | 0.5676 | 0.6953 | 0.5967 | −0.2245 |

**Reading:** dropping history collapses the model below the majority baseline (0.5745 vs 0.6229) — the two history features carry almost all the accuracy. Dropping ratios *improves* test accuracy to 0.8015 (while ROC-AUC slips to 0.8480) and dropping growth improves it to 0.7954 (ROC-AUC 0.8506) — the ratios and growth features add no accuracy beyond history and size-sector; their contribution is ranking signal only. History alone (2 features) matches the rest-prev1-only rule on accuracy exactly (0.7953) and beats the full model on accuracy. Ratios alone (0.5676) are below the majority baseline on accuracy. The 99-feature set was never pruned; the ablation is the first such analysis, and it supports a Phase 12 recommendation (drop or regularise the ratio block, or run a proper selection study) rather than a change to the headline — the +0.0094 drop-ratios gain was not significance-tested here and is not claimed as an improvement (issue m7).

## 5.7 Seed stability (script B)

XGBoost and LightGBM, same protocol, seeds 0, 1, 2, 42, 123 (seed changes the booster randomness; CV folds are deterministic given the sorted train order):

| Seed | XGB test acc | XGB ROC-AUC | XGB F1 | XGB val acc | XGB CV mean | LGBM test acc |
|---|---|---|---|---|---|---|
| 0 | 0.7917 | 0.8496 | 0.7256 | 0.7666 | 0.8314 | 0.7875 |
| 1 | 0.7916 | 0.8495 | 0.7258 | 0.7652 | 0.8316 | 0.7875 |
| 2 | 0.7935 | 0.8504 | 0.7271 | 0.7693 | 0.8316 | 0.7875 |
| 42 (reported) | 0.7921 | 0.8500 | 0.7264 | 0.7672 | 0.8308 | 0.7875 |
| 123 | 0.7908 | 0.8500 | 0.7243 | 0.7639 | 0.8311 | 0.7875 |
| **Mean ± sd** | **0.7919 ± 0.0010** | **0.8499 ± 0.0004** | **0.7258 ± 0.0010** | **0.7664 ± 0.0020** | **0.8313 ± 0.0004** | **0.7875 ± 0.0000** |
| **Range** | 0.0027 | 0.0009 | 0.0028 | 0.0054 | 0.0008 | 0.0000 |

The headline is seed-stable to about ±0.001 (1 sd) on test accuracy — far tighter than Project 60's ±0.005, because n = 20,787 and the model is dominated by two binary history features. Two consequences: (a) the seed range (0.0027) is *smaller* than the XGBoost–LightGBM accuracy gap (0.0046), which corroborates the McNemar significance in §5.5; (b) LightGBM is **exactly seed-invariant** (identical metrics at all 5 seeds, sd 0.0000) — at these settings (no bagging fraction, no feature fraction) its `random_state` has no effect, so any seed-stability claim for LightGBM is vacuous (issue m3). The paper should report the seed-42 numbers as primary and note the ±0.001 seed sd for XGBoost.

## 5.8 Missing experiments (recorded, not run)

| Missing experiment | Why it matters | Status |
|---|---|---|
| Hyperparameter search for any model | All 4 models use fixed pilot settings; "best model" means best at these settings only | **Not run.** No tuning protocol exists in the project. |
| Beneish / Dechow partial-score recomputation | Would make the classic-baseline comparison this audit's own measurement instead of 65-A's | **Not run in this phase.** Values quoted from 65-A (verification log 145/145 PASS). |
| Held-out-company split (generalisation across firms) | 81.6% of test rows are CIKs also in train; company-level generalisation is untested | **Not run.** Panel design is the task as posed; record as a limitation (issue m6). |
| Recalibration (Platt / isotonic) + threshold re-tuning on val | Calibration is poor (Brier 0.1598, ECE 0.1087); probabilities cannot be quoted as-is | **Not run.** Phase 12 recommendation. |
| Feature-selection study (beyond this audit's ablation) | Drop-ratios improves accuracy (+0.0094); the 99-feature set was never pruned | **Not run in the project.** This audit's ablation is the first analysis. |

No tuning was run in this phase: a tuning study would be legitimate future work, not a Phase 5 requirement, and running one here would have needed a validation-based protocol the audit does not own (and the current selection already consumes the test set — tuning on top of that would compound check 1). Its absence is recorded as a limitation of the *project*, not of this audit.

---

# PHASE 6 — Training & Validation Verification

## 6.1 The procedure as built (corrected notebook cells 22–32)

1. **Features:** 99 features per company-year (25 numeric + 74 sic2/exchange dummies), built from as-filed (`*_orig`) values only, plus lagged history (`rest_prev1`, `rest_count_prev3`), presence counts (`n_metrics_reported`, `n_missing_fin`), size, duration and growth/Beneish features (cells 23–24). The three leaking same-period signal features are dropped.
2. **Split:** by period-end year — train ≤ 2020 (100,868 rows, positive rate 0.3625), val 2021–2022 (17,018, 0.2979), test ≥ 2023 (20,787, 0.3771). No year straddles the split.
3. **Preprocessing:** `prep()` winsorises each numeric feature to the train 1st/99th percentiles and fills NaN with the train median; the one-hot encoder is fit on train only (cell 26). Train-only statistics, verified in code and by refit.
4. **Model selection:** all four models trained on train, evaluated on val and test; the best model is chosen by **test accuracy** (cell 32, `best_row = max(test rows, key=accuracy)`) — see check 1.
5. **CV:** 3-fold `TimeSeriesSplit` on train sorted by `pyear` only, on the pre-prepped train matrix, for the best model only (cell 32).
6. **Threshold sweep:** thresholds 0.30–0.70 evaluated on **val only**; headline kept at the standard 0.5 threshold; test-at-best-threshold reported separately (cell 32).
7. **Final evaluation:** selection table, feature importance, demo (first 3 distinct test CIKs), confusion counts in 65-A (cells 32–34).
8. **Seed:** 42 everywhere (all four models, CV folds, 65-A bootstrap).

## 6.2 The 8 checks — strictly verified

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Test never used for tuning | **FAIL** | Corrected cell 32 selects the best model by **test accuracy** (`best_row = max(test rows, key=accuracy)`), and the 90% gate is evaluated on test. Consequences measured in this phase: (a) the CV ranking would select **LightGBM (0.8318)**, not XGBoost (0.8308); (b) the val ranking happens to agree with test (XGBoost first on both), so the winner is unchanged vs val-based selection, but not vs CV-based selection; (c) the threshold sweep is correctly val-only and does not touch test for selection. The test set is therefore a *selection* set, not an untouched holdout, and the headline test numbers carry an optimistic selection bias of unquantified size (bounded by the small spread between the top models and by the seed sd of ±0.001). Note: 65-A report §31 states the headline model "is selected on validation accuracy", but the code selects on test accuracy — a text/code mismatch for Phase 8/12. The honest correction is a validation-based selection (or nested CV) in Phase 12 — or, at minimum, leading with the CV numbers and labelling the test numbers as selection-influenced. |
| 2 | Feature selection uses no test info | **PASS** | No feature selection was performed in the project: all 99 features are used, for all models. The three dropped features were dropped on leakage grounds (Phase 2/3), not by any test-set statistic. This audit's ablation (§5.6) was computed *after* the fact and does not feed back into any reported model. Nothing to leak. |
| 3 | Scaling / imputation fit on train only | **PASS, with a minor caveat** | Medians, winsorisation bounds and the one-hot encoder are computed on `train` only (cell 26) and applied identically to val/test — verified by code read and by exact refit. Imputation is median-fill (train median); winsorisation is train-quantile clipping. Caveat (minor, issue m2): the CV in cell 32 runs on the *pre-prepped* training matrix, so the validation folds contribute to the medians/bounds. Quantified in this phase by re-running CV with prep inside each fold: 0.8307 vs 0.8308 pre-fit — delta **−0.0002**, negligible at n = 100,868. |
| 4 | CV correctly implemented | **PASS, with a reporting note** | 3-fold TimeSeriesSplit on train only, sorted by `pyear`; folds reproduce exactly in the independent refit ([0.8426, 0.8326, 0.8172], mean 0.8308). Test ROC-AUC (0.8500) sits above the CV mean, as §6.6 discusses. Two notes: (a) the rows are sorted by `pyear` only, so within a year the order is by CIK, not by exact `period_end` date — the folds are year-blocked rather than strictly chronological (Phase 3, C-08); (b) the reported "±" is the **population** std (NumPy default, ddof=0): 0.8308 ± 0.0104, while the sample std (ddof=1) is 0.0128 — the ± understates fold spread slightly and the convention is unstated (issue m1). |
| 5 | Validation independent where required | **PARTIAL** | CV itself is independent of the test set (train only) — that part is clean. But because model selection consumed the test set (check 1), there is no independent validation of the *selected* model anywhere in the project. The CV numbers validate the *procedure* (XGBoost at fixed settings generalises roughly as CV predicts), not the *selection*. This is the same root cause as check 1, counted once (issue M1). |
| 6 | Duplicates cannot leak between splits | **PARTIAL — no exact-duplicate leak, residual timing leak bounded** | Exact-duplicate leakage: none found — the split is by year, no row appears in two splits, and the feature/target construction was re-verified in Phases 2–3. Residuals: (a) **panel overlap by design** — 81.6% of test rows (5,844 of 7,267 test CIKs) belong to companies also present in train, so company-level generalisation is untested (issue m6); (b) **the history features are post-dated** — 69.81% of rest_prev1 = 1 flags were filed after the current period's original filing date (§6.4), so the headline rests partly on information a real-time forecaster would not yet have; the strict-PIT refit bounds the effect at test 0.6757 (issue M3); (c) the remaining presence feature is clean — the `n_missing_fin` PIT rebuild changes 0 rows (§6.4). |
| 7 | Results come from actual predictions | **PASS** | Independent refits from the on-disk data reproduce every reported number exactly: all four models (48/48 metric values, delta 0.0000, §5.3), the CV folds, the threshold sweep, the top-15 importances, the demo, all seven ablation configs (§5.6), the rest-prev1-only rule (§5.4), the strict-PIT-history refit (§6.4) and the calibration Brier score (§6.3). Predictions saved (`phase5_6_predictions.npz`, `phase5_6_test_frame.csv`). Nothing is a typed-in number in the *results*; the hard-coded literals Phase 3 found in the original were fixed in the corrected notebook. |
| 8 | Reported performance reproducible | **PASS for the corrected run; qualified for the original leaking run** | Corrected run: bit-exact on refit (see check 7) in this environment (sklearn 1.9.1 / XGBoost 3.4.1 / LightGBM 4.7.0). The 65-A bootstrap CI for test accuracy reproduces exactly via the 1,000-resample method ([0.7864, 0.7980], §6.3). Qualification: the *original* leaking headline (0.8627 / 0.9438) also reproduces exactly (Phase 3) but is invalid as a forecast — it measures the restatement process itself (Phase 2, P2-1). A paper leading with the corrected numbers must present the leaking numbers only beside the leak audit. |

**Check tally: 4 PASS (2, 3, 4, 7 — with minor caveats on 3 and 4), 1 qualified PASS (8), 2 PARTIAL (5, 6), 1 FAIL (1).**

## 6.3 Recomputed headline numbers + confidence intervals

All from the independent refit (scripts A–B), cleaned feature set:

| Quantity | Point estimate | 95% interval | Method |
|---|---|---|---|
| Test accuracy, XGBoost (16,465/20,787) | **0.7921** | **[0.7865, 0.7975]** | Wilson score interval |
| Test accuracy, XGBoost (bootstrap) | 0.7921 | [0.7865, 0.7977] | Percentile bootstrap, 10k resamples, seed 42 |
| Test accuracy, XGBoost (65-A method) | 0.7921 | **[0.7864, 0.7980]** | Percentile bootstrap, 1,000 resamples, seed 42 — **reproduces 65-A's CI exactly** |
| Test accuracy, LightGBM (16,369/20,787) | 0.7875 | [0.7818, 0.7930] | Wilson |
| Test accuracy, LR (16,063/20,787) | 0.7727 | [0.7670, 0.7784] | Wilson |
| Test accuracy, RF (15,975/20,787) | 0.7685 | [0.7627, 0.7742] | Wilson |
| Val accuracy, XGBoost (13,056/17,018) | 0.7672 | [0.7608, 0.7735] | Wilson |
| Test F1, XGBoost | **0.7264** | [0.7185, 0.7343] | Bootstrap 10k, seed 42 |
| Test ROC-AUC, XGBoost | **0.8500** | [0.8445, 0.8555] | Bootstrap 10k, seed 42 |
| Test avg precision, XGBoost | 0.7897 | [0.7803, 0.7988] | Bootstrap 10k, seed 42 |
| 3-fold CV ROC-AUC, XGBoost | 0.8308 ± 0.0104 (ddof=0) | fold range [0.8172, 0.8426] | Folds [0.8426, 0.8326, 0.8172] |
| 3-fold CV ROC-AUC, LightGBM | 0.8318 | fold range [0.8193, 0.8428] | Folds [0.8428, 0.8334, 0.8193] |
| Train accuracy, XGBoost | 0.7954 | — | — |
| Train–test gap, XGBoost | 0.0033 | — | — |

Notes: (a) the Wilson and bootstrap intervals for test accuracy agree to ~0.0002, as expected at this n; (b) the bootstrap CIs for F1 / ROC-AUC / avg precision are the first uncertainty quantification on those metrics — the REPORT previously reported no CI of any kind, and 65-A reported bootstrap CIs for accuracy/ROC-AUC/precision/recall only; (c) the XGBoost and LightGBM Wilson intervals overlap ([0.7865, 0.7975] vs [0.7818, 0.7930]) even though the paired McNemar test is significant (§5.5) — the paired test is the correct comparison for two models on the same test set; (d) the 90% gate is far outside every interval: even the Wilson upper bound (0.7975) and the test accuracy at the best val threshold (0.8060) are ~10 points below 0.90.

**Calibration (new measurement, test set):** XGBoost Brier score **0.1598** (reproduces 65-A exactly), log-loss 0.4904, 10-bin expected calibration error **0.1087**; LightGBM Brier 0.1600, ECE 0.1063. The model **over-predicts in every bin below 0.86** — only the top bin is calibrated:

| Bin (predicted) | n | Mean predicted | Observed | Gap |
|---|---|---|---|---|
| [0.0, 0.1) | 1,519 | 0.0458 | 0.0178 | +0.0280 |
| [0.1, 0.2) | 1,214 | 0.1526 | 0.0675 | +0.0851 |
| [0.2, 0.3) | 3,229 | 0.2604 | 0.1378 | +0.1226 |
| [0.3, 0.4) | 4,417 | 0.3471 | 0.1976 | +0.1495 |
| [0.4, 0.5) | 2,453 | 0.4414 | 0.2756 | +0.1658 |
| [0.5, 0.6) | 840 | 0.5416 | 0.3750 | +0.1666 |
| [0.6, 0.7) | 613 | 0.6483 | 0.4356 | +0.2127 |
| [0.7, 0.8) | 1,212 | 0.7597 | 0.6147 | +0.1450 |
| [0.8, 0.9) | 3,971 | 0.8561 | 0.8048 | +0.0513 |
| [0.9, 1.0] | 1,319 | 0.9190 | 0.9196 | −0.0006 |

The quoted bin values (0.1526 vs 0.0675; 0.4414 vs 0.2756; 0.7597 vs 0.6147; 0.9190 vs 0.9196) match 65-A's calibration paragraph exactly. A deployed version needs recalibration before its probabilities are quoted to users (issue M4).

**Confusion counts, XGBoost test (0.5 threshold):** TN 10,729 / FP 2,219 / FN 2,103 / TP 5,736 — 0.3869 false alarms per caught restatement, miss rate 0.2683 among true restatements. The model raises 2,219 false alarms to catch 5,736 of 7,839 true restatements and misses 2,103.

## 6.4 Point-in-time residuals — the two open items, both closed by measurement

### (a) `n_missing_fin` PIT test (Phase 2 open item P2-10) — CLEAN

Following Phase 2's definition for `n_metrics_reported` (presence from the signal table's `earliest_value` where a signal row exists, otherwise the annual-table presence): for each of the 24 `fin_cols`, PIT presence is the earliest-value presence if the metric has signal rows, else the annual-table presence. 16 of the 24 columns have signal coverage; the 8 without coverage are `free_cash_flow`, `gross_margin`, `operating_margin`, `net_margin`, `current_ratio`, `debt_to_equity`, `return_on_assets`, `return_on_equity` (ratios and free cash flow are not XBRL facts in the signals table, so no as-filed presence exists for them). **Result: 0 of 138,673 rows change; mean abs diff 0.0000; max abs diff 0; every one of the 24 per-column change counts is 0.** Refitting XGBoost with `n_missing_fin` replaced by its PIT version gives byte-identical prep matrices and test accuracy 0.7921 (delta 0.0000). Like `n_metrics_reported`, `n_missing_fin` is PIT-clean: a metric's presence in the annual table never reflects a later filing. The feature (importance 0.0535, 4th) measures filing completeness as originally filed, not restatement activity.

### (b) Strict-PIT-history sensitivity (65-A lower bound) — REPRODUCED EXACTLY

Rebuilding `rest_prev1` / `rest_count_prev3` so that a prior restatement counts only when its amendment (`latest_filed_date` of the prior period's material signal rows) was filed on or before the current period's original filing date (`earliest_filed_date` of the current period's signal rows, or period end + 73 days where the current period has no signal rows — the measured median lag), and refitting XGBoost on the otherwise identical cleaned set:

| | Headline (final-status history) | Strict-PIT history | Δ |
|---|---|---|---|
| Val accuracy / ROC-AUC | 0.7672 / 0.8236 | **0.6421 / 0.7728** | −0.1251 / −0.0508 |
| Test accuracy | **0.7921** | **0.6757** | **−0.1164** |
| Test precision / recall / F1 | 0.7211 / 0.7317 / 0.7264 | 0.5479 / 0.7997 / 0.6503 | −0.1732 / +0.0680 / −0.0761 |
| Test ROC-AUC / avg precision | 0.8500 / 0.7897 | 0.8034 / 0.7306 | −0.0466 / −0.0591 |

Every number matches 65-A's reported sensitivity exactly (val 0.6421/0.7728; test 0.6757/0.8034). The timing audit behind it also reproduces exactly: 44,129 modelled rows have rest_prev1 = 1; the prior amendment postdates the current filing in **69.81%** of them (measured filing dates only: 66.82%; measured test-only: 48.99%); median lag 362 days; 30,808 rows change rest_prev1 under the strict rebuild and 36,335 change rest_count_prev3; 22.22% of all modelled rows are affected. The headline therefore sits between two honest bounds — **0.7921 accuracy with prior-period final status, and 0.6757 with strictly knowable history** — and the ranking holds up better than the accuracy (ROC-AUC 0.8034 vs 0.8500). The headline must not be presented as a real-time forecast (issue M3).

## 6.5 Per-year and per-group breakdowns, and the demo

**Target rate by year (all modelled rows):** 2009 0.1912 (n=7,187), 2010 0.2635, 2011 0.3922, 2012 0.4369, 2013 0.4345, 2014 0.3894, 2015 0.4195, 2016 0.4307, 2017 0.4239, 2018 0.3262, 2019 0.3033, 2020 0.3027, 2021 0.2848, 2022 0.3120, 2023 0.3409, 2024 0.4118, 2025 0.3823.

**Per-year test performance (XGBoost):**

| Year | n | Pos rate | Acc | F1 | ROC-AUC | rest-prev1 rule acc |
|---|---|---|---|---|---|---|
| 2023 | 7,544 | 0.3409 | 0.7818 | 0.6789 | 0.8256 | 0.7751 |
| 2024 | 6,923 | 0.4118 | 0.7809 | 0.7201 | 0.8408 | 0.7799 |
| 2025 | 6,320 | 0.3823 | 0.8166 | 0.7792 | 0.8889 | 0.8364 |

**Per-year val performance (XGBoost):** 2021 (n=8,790, pos rate 0.2848): acc 0.7543, F1 0.6159, ROC-AUC 0.8160, rule acc 0.7827. 2022 (n=8,228, pos rate 0.3120): acc 0.7810, F1 0.6663, ROC-AUC 0.8315, rule acc 0.7946.

**The val positive-rate dip, investigated:** the val rate of 0.2979 is not a one-year anomaly and not a split error — both val years are low (2021 0.2848, the lowest of any year after 2010; 2022 0.3120), and the whole 2018–2022 block runs at 0.28–0.33 against 0.39–0.44 in 2011–2017. It is a genuine regime shift in the restatement rate (or in the target's sensitivity to the filing environment), and it explains the val/test gap: the model is tuned on a low-rate regime (val) and evaluated on a higher-rate one (test 0.3771). Two consequences: (a) the threshold sweep's val gain does not fully transfer — best val threshold 0.7 lifts val accuracy by +0.0345 (0.7672 → 0.8017) but test by only +0.0139 (0.7921 → 0.8060); per val year at 0.7: 2021 0.7948, 2022 0.8092; (b) the headline pools three test years whose ROC-AUCs span 0.8256–0.8889, with 2025 alone (acc 0.8166, AUC 0.8889) pulling the pooled numbers up — the pooled headline is not representative of any single year (issue m5).

**Per-group breakdown (test, XGBoost):**

| Grouping | Worst group | Best group |
|---|---|---|
| rest_prev1 = 0 (n=13,567, pos 0.1796) vs = 1 (n=7,220, pos 0.7482) | prev1=0: F1 0.2156, ROC-AUC 0.6806 — the model barely ranks within no-history rows | prev1=1: acc 0.7813, F1 0.8716, ROC-AUC 0.7426 |
| rest_count_prev3 = 0 (pos 0.1560) / 1 (0.4516) / 2 (0.5930) / 3 (0.8512) | count=0: F1 0.1291, AUC 0.6607 | count=3: acc 0.8615, F1 0.9243 |
| Exchange: NYSE 0.8096/0.8659; Nasdaq 0.7969/0.8473; OTC 0.7317/0.7843; missing 0.7907/0.8468; CBOE 0.9231 (n=52) | OTC (n=2,423): acc 0.7317, F1 0.6007 | NYSE (n=5,683) |
| n_missing_fin 0 (n=123, pos 0.5447) / 1–5 (0.4452) / 6–12 (0.3831) / 13–24 (0.1327) | 1–5 missing: acc 0.7768 | 13–24 missing: acc 0.8830 (majority-driven; F1 0.5394, AUC 0.8598) |
| log_assets quartile Q1 → Q4 | Q1 (smallest): acc 0.7250, AUC 0.7546 | Q4 (largest): acc 0.8415, AUC 0.8984 — a strong size gradient |
| SIC2 top 6: 28 (0.7879/0.7988), 36 (0.7888/0.8231), 38 (0.8070/0.8199), 60 (0.9270/0.8798), 67 (0.7511/0.8698), 73 (0.7773/0.8332) | 67 (n=1,651): acc 0.7511 | 60 depository institutions (n=1,192, pos rate 0.1158): acc 0.9270 |

The group pattern is consistent: the model is strong where history and size point the same way (repeat restaters, large firms, banks) and weak where it must rank from financials alone (no-history rows: ROC-AUC 0.6806; smallest firms: 0.7546; OTC: 0.7843).

**Demo (first 3 distinct test CIKs, corrected notebook cell 34):** 3/3 correct, same rows as the Phase 3 corrected run — CIK 0000001750, 2023-02-28, predicted 0 / true 0, P = 0.0555; CIK 0000001800, 2023-12-31, predicted 0 / true 0, P = 0.4803; CIK 0000001961, 2023-12-31, predicted 1 / true 1, P = 0.7020. All three rows are from the earliest test CIKs, all period-ends in 2023, and the second row's probability (0.4803) sits almost on the 0.5 threshold — a convenience sample, not a representative one, and it must never be quoted as evidence (issue m4).

## 6.6 Overfitting / underfitting / generalisation verdict

- **Train–test gaps are small:** XGBoost 0.7954 → 0.7921 (gap +0.0033); LightGBM 0.8059 → 0.7875 (+0.0184, the largest); RF 0.7698 → 0.7685 (+0.0013); LR 0.7665 → 0.7727 (−0.0062, test above train). No model memorises train in a harmful sense — the gaps are honest capacity on a hard problem, not leakage, now that the leaking features are dropped. (Contrast the leaking run, where XGBoost train was 0.8812 vs test 0.8627.)
- **CV and test agree in the expected direction for ranking:** CV ROC-AUC 0.8308 vs test 0.8500 — test ranking is *better* than CV predicts, driven by the easier 2025 test year (ROC-AUC 0.8889) and by the higher test positive rate. The gap is a year effect (§6.5), not leakage: the same pattern appears for LightGBM (CV 0.8318 vs test 0.8489).
- **The model is history-limited, not data-limited in the usual sense:** the ablation shows the financial ratios contribute ranking but no accuracy, and the seed analysis shows ±0.001 noise — more training rows would not fix the history dependence. The binding constraints are the post-dated history (§6.4) and the absence of any feature that separates first-time restaters (ROC-AUC 0.6806 within rest_prev1 = 0 rows).
- **Generalisation beyond this dataset: none demonstrated.** Single dataset, single time split, no external validation, no held-out-company split (81.6% of test rows are companies also in train). No generalisation claim is defensible, and none is made in the REPORT beyond the dataset.

## 6.7 Reproducibility verdict

- **Corrected run: REPRODUCIBLE, bit-exact.** Independent refit reproduces every measured number (all four models, CV folds, threshold sweep, importances, demo, ablations, PIT-history refit, rest-prev1 rule, calibration Brier). Seed 42 is used consistently; the environment (sklearn 1.9.1 / XGBoost 3.4.1 / LightGBM 4.7.0) is recorded.
- **65-A cross-checks: REPRODUCED.** The 65-A bootstrap accuracy CI ([0.7864, 0.7980]), the rest-prev1-only rule (all six metrics), all seven ablation configs, the strict-PIT-history sensitivity (all six test metrics + both val metrics), the PIT timing shares (69.81% / 66.82% / 48.99%, median lag 362 days) and the calibration Brier/bins all reproduce exactly from this audit's independent code. The 65-A journal report's numbers are confirmed, not merely quoted.
- **Uncertainty now quantified for the first time in the project:** Wilson CIs for every model's test accuracy, bootstrap CIs (10k) for F1 / ROC-AUC / avg precision, seed sd ±0.001, paired-bootstrap CIs for model differences, per-year and per-group breakdowns. None of these existed in the REPORT; 65-A had bootstrap CIs for four metrics only.
- **Not independently recomputed in this phase:** the partial Beneish M-score and Dechow F-score baselines (quoted from 65-A, verification log 145/145 PASS). A future phase that re-runs them should record them as this audit's own measurements.

---

# ISSUE LIST (Phases 5 + 6)

## Critical (0)

None. No reported headline number is wrong; no result is fabricated; no model was evaluated on data it trained on (exact-row sense); the leak is already fixed by the Phase 3 corrected notebook.

## Major (5)

| # | Issue | Evidence | Required action (Phase 12 / final paper) |
|---|---|---|---|
| M1 | **Model selection uses the held-out test set; no validation-based selection exists.** Corrected cell 32 picks the best model by test accuracy. CV ranking would select LightGBM (0.8318) over XGBoost (0.8308). The test set is a selection set, not an untouched holdout. | Cell 32 code; §5.3 rankings; §6.2 check 1 | Select on val accuracy (or nested CV) in Phase 12; or lead with CV numbers and label test numbers selection-influenced. Also fix 65-A report §31, which states selection was on validation accuracy when the code selects on test. |
| M2 | **The full cleaned model does not beat the one-feature rest-prev1-only rule on accuracy.** Rule: test 0.7953, val 0.7885; model: test 0.7921, val 0.7672. Difference not significant (McNemar p = 0.076; paired-bootstrap acc CI [−0.0067, +0.0002]). History-only XGBoost also ties the rule at 0.7953. | §5.4, §5.5, §6.5 per-year table | Lead with the rule as the comparator; claim only the ranking edge (ROC-AUC 0.8500 vs 0.7744) and the F1 edge (+0.0090, CI excludes 0). Do not present 0.7921 as beating the simple baseline on accuracy. |
| M3 | **The headline history feature is post-dated; the headline is not a real-time forecast.** 69.81% of rest_prev1 = 1 flags were filed after the current period's original filing date; the strict-PIT-history refit gives test 0.6757 / ROC-AUC 0.8034, 11.64 points below the headline. | §6.4(b); timing shares reproduce 65-A exactly | Report the 0.6757 lower bound beside the 0.7921 headline everywhere the headline appears; never present the headline as a real-time forecast. |
| M4 | **Calibration is poor.** Brier 0.1598, ECE 0.1087; the model over-predicts in every bin below 0.86 (worst gap +0.2127 in [0.6, 0.7)); only the top bin is calibrated. | §6.3 calibration table | Recalibrate (Platt/isotonic, fit on val) before quoting probabilities; do not quote raw predicted probabilities to users. |
| M5 | **No hyperparameter tuning was performed for any model.** All four models use fixed pilot settings; there is no tuning protocol, no search, and no validation-based tuning. "Best model" means best at these fixed settings only. | Corrected cells 28–31 (fixed dicts); §5.8 | Disclose as a limitation; do not claim the comparison identifies the best gradient-boosting model, only the best of the four fixed configurations. |

## Minor (8)

| # | Issue | Evidence |
|---|---|---|
| m1 | CV "±" is the **population** std (NumPy ddof=0), not the sample std: 0.8308 ± 0.0104 (sample 0.0128). The ± understates fold spread slightly and the convention is unstated. | §6.3; script A fold checks |
| m2 | CV runs on the pre-prepped train matrix, so validation folds contribute to the medians/bounds. Quantified: CV delta −0.0002 — negligible at n = 100,868, but methodologically unclean. | §6.2 check 3; script A in-fold CV |
| m3 | LightGBM is exactly seed-invariant (identical metrics at all 5 seeds, sd 0.0000) — at these settings its `random_state` has no effect (no bagging/feature fraction), so any seed-stability claim for LightGBM is vacuous. | §5.7 |
| m4 | Demo is n = 3, first 3 distinct test CIKs, all 2023, second row P = 0.4803 almost on the threshold. REPORT already treats it as an illustration; keep it that way and never quote it as evidence. | §6.5 |
| m5 | Per-year instability: test accuracy spans 0.7809–0.8166 and ROC-AUC 0.8256–0.8889 across 2023–2025; the val→test threshold transfer is partial (val +0.0345 vs test +0.0139 at thr 0.7). The pooled headline is not representative of any single year. | §6.5 |
| m6 | Panel overlap: 81.6% of test rows (5,844 of 7,267 test CIKs) are companies also present in train; company-level generalisation is untested — no held-out-company split exists. | §6.2 check 6; script B |
| m7 | Dropping ratios *improves* test accuracy (0.8015 vs 0.7921 full) and dropping growth improves it to 0.7954, while ROC-AUC slips slightly. The 99-feature set was never pruned; the gain was not significance-tested here and is not claimed as an improvement. | §5.6 |
| m8 | "Best" depends on the metric: XGBoost beats LightGBM on accuracy significantly (McNemar p = 0.0002) but not on F1 (paired-bootstrap CI [−0.0003, +0.0055] includes 0), and loses on CV (0.8308 vs 0.8318). A single-metric "best model" claim overstates the separation. | §5.5 |

**Issue count: 0 critical, 5 major, 8 minor — 13 total (Phases 5+6 only).**

---

# Evidence index

All files under `~/workspace/master-research-audit/working/65/` (originals untouched; pre/post md5 diff empty):

| File | Contents |
|---|---|
| `phase5_6_model_validation.md` (this file) | Phases 5 + 6 report |
| `phase5_6_a.py` + `phase5_6_log_a.txt` | Independent refit of all 4 models on the cleaned set (corrected cells 0–27 in-process); comparison vs corrected run (max delta 0.0000); CV prefit + in-fold prep; threshold sweep; importances; demo; sig_rows per row; strict-PIT history columns; n_missing_fin PIT rebuild; predictions + test/pit frames |
| `phase5_6_refit.json` | Full-precision refit metrics, comparison table, CV folds, threshold sweep, top-15 importances, demo, PIT timing, n_missing_fin PIT result |
| `phase5_6_b.py` + `phase5_6_log_b.txt` (+ `phase5_6_log_b_stdout.txt`) | Wilson CIs; bootstrap 10k + 65-A-method 1k CIs; McNemar + paired bootstrap; baselines (rest-prev1 rule, sig_rows rule); confusion counts; calibration; per-year + per-group breakdowns; company overlap; 5-seed stability; 7-config ablation. **Note:** script B's final section (PIT-history/nmissing refits, gate, rankings) hit two CSV round-trip dtype errors in the merge keys and was not written to JSON in that script; those sections were completed instead in script C with the dtype fix, and script B was run twice with identical logged values for every section it completed. |
| `phase5_6_c.py` + `phase5_6_log_c.txt` + `phase5_6_results_c.json` | Strict-PIT-history refit (reproduces 65-A exactly); n_missing_fin-PIT refit (matrices identical, delta 0.0); 90%-gate check; selection rankings |
| `phase5_6_results_d.json` | Per-year rest-prev1 rule (val + test) and Wilson val-accuracy CIs (cheap recomputation from saved predictions, alignment-checked) |
| `phase5_6_predictions.npz` | Train/val/test true labels + per-model predicted labels and probabilities (LR/RF/XGB/LGBM) |
| `phase5_6_test_frame.csv` | Test frame (20,787 rows): labels, pyear, rest_prev1, sig_rows, PIT columns, n_missing_fin (+PIT), SIC2, exchange, log_assets, per-model predictions/probabilities |
| `phase5_6_pit_frame.csv` | All 138,673 modelled rows: PIT history columns, n_missing_fin (+PIT), sig_rows, filing/amendment dates |
| `phase5_6_pre_run_md5.txt`, `phase5_6_post_run_md5.txt` | md5s of the 6 original project files + corrected notebook + executed corrected notebook + corrected results_summary.csv before/after — identical |

**Blockers:** none. **Open items carried forward:** validation-based model selection (or nested CV) to replace test-based selection; the strict-PIT lower bound (0.6757) must travel with the headline into Phase 12/22; recalibration before probabilities are quoted; a feature-pruning study for the ratio block; a held-out-company split for a company-level generalisation claim; independent recomputation of the Beneish/Dechow partial baselines.
