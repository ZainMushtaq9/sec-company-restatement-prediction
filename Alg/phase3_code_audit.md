# Phase 3 — Notebook Code Audit — Project 65: SEC Fundamentals — Predicting SEC Restatements from Fundamentals

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026 ~12:00–12:30 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Notebook audited:** `~/workspace/kaggle-original/65-sec-fundamentals/65-sec-fundamentals-original.ipynb`
  (32 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically with
  `tokenize` + `ast`; 416 source lines; code byte-identical to
  `github/65-sec-fundamentals-github.ipynb`: same md5 `7e5a7ed775cd129188668d913cea49b9`,
  same 32 cells, same stored outputs. The two files are the same file in two locations,
  not two transcripts.)
- **Method:** every code cell read in full (cell dump in the audit session); hard-coded-result
  scan (all staged result literals — see C-02/C-03); clean-kernel re-execution via
  **nbclient** with `~/workspace/venv_nb/bin/python` (nbclient, scikit-learn 1.9.1,
  XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, NumPy 2.5.5) in an isolated scratch dir
  (`working/65/reexec/`, **no data copy** — the notebook's own `find_file()` resolves the
  on-disk data dir, per the SEC reuse rule), so the project folder was never written to.
  Independent in-process re-execution of cells 0–28 plus the three model-selection models
  (`working/65/verify_selection_models.py`). Independent recomputation of the dataset claims
  in Phase 2 (`phase2_audit.py`, `phase2_followup_log.txt`).
- **Headline verdict: NEEDS CORRECTION — one Critical defect, fixed in the corrected
  notebook.** The notebook's headline (XGBoost test **0.8627**, ROC-AUC **0.9438**) is a
  genuine computation — the clean-kernel re-execution reproduces it exactly (30 of 32 cells
  byte-identical, the other 2 differing only in the printed data path, §1) — and the CV
  design, the train-only preprocessing, and the threshold discipline are all correct.
  But the three strongest features (`sig_rows` importance 0.3411, `mean_distinct` 0.0740,
  `mean_competing` 0.0622) are built from the same signal rows that define the target, for
  the same (cik, period_end) being predicted — Phase 2 proved P(restated=1 | sig_rows>0) =
  0.6101 vs 0.0000 given sig_rows=0, with 100% of positives carrying a signal row (C-01).
  Dropping them (the 65-A correction) cuts the headline to **0.7921 / 0.8500**, reproduced
  **exactly** by this audit's corrected notebook (§4) — including the CV mean (0.8308) and
  the full top-15 importance list. A second Major defect: the LR/RF/LightGBM rows of
  `results_summary.csv` are hard-coded literals in cell 29, not computed by the notebook
  (C-02) — verified accurate (36/36 values at 4 dp, §3), so this is provenance, not
  fabrication, and it is fixed by training all four models in the corrected notebook.
  **The 0.8627/0.9438 headline must never be quoted without the leak audit; the honest
  headline is the cleaned 0.7921/0.8500.**

## 1. Clean-kernel re-execution of the ORIGINAL notebook

- **Command:** `~/workspace/venv_nb/bin/python run_reexec.py` — nbclient `NotebookClient`,
  kernel `python3` (venv_nb), `timeout=3600`, cwd `working/65/reexec/` (notebook copy only;
  data resolved through the notebook's absolute fallback path to the on-disk data dir).
  Log: `working/65/phase3_sequence.log`.
- **Result — SUCCESS, 8 Dec 2026 ~06:32 UTC. Runtime 39.8 s** (vs 1m3s for the published
  Kaggle V1 run). **Exit code 0. Errors: 0. Execution counts: 1–32 sequential, all 32
  cells.** Stdout compared cell-by-cell against the stored outputs — **identical in 30 of
  32 cells**; the 2 differing cells (1 and 2) differ only in the printed data path
  (stored run: `data/company_fundamentals_annual.csv`; scratch run:
  `/home/hatch/workspace/kaggle-original/65-sec-fundamentals/data/company_fundamentals_annual.csv`)
  because the scratch dir has no `data/` subfolder and `find_file()` falls through to the
  absolute path. Every number is identical. **Inline images:** 2 in the re-executed
  notebook, same as the stored original, and **byte-identical (md5)** to the stored PNGs
  and to the staged `github/figures/` PNGs (fig01 `fa6bf326…`, fig02 `41d035a3…`).
- **Headline numbers reproduced exactly (local run, sklearn 1.9.1 / XGBoost 3.4.1):**

| Metric | Stored output | Re-executed | Delta |
|---|---|---|---|
| XGBoost test acc (n=20,787) | 0.8627 | 0.8627 | 0 |
| Test precision / recall / F1 | 0.7741 / 0.8978 / 0.8314 | 0.7741 / 0.8978 / 0.8314 | 0 |
| Test ROC-AUC / avg precision | 0.9438 / 0.8907 | 0.9438 / 0.8907 | 0 |
| Val acc / ROC-AUC | 0.8550 / 0.9443 | 0.8550 / 0.9443 | 0 |
| Train acc | 0.8812 | 0.8812 | 0 |
| CV ROC-AUC (3-fold TimeSeriesSplit, train only) | 0.9476 (folds 0.9577, 0.9460, 0.9391) | identical, same folds | 0 |
| Threshold sweep: best 0.7 → val 0.8741, test 0.8665; headline at 0.5 | as stored | identical | 0 |
| Feature importance top 3 (sig_rows 0.3411, rest_prev1 0.2447, mean_distinct 0.0740) | as stored | identical (all 15) | 0 |
| Demo | 3/3 (CIK 0000001750 2023-02-28 0/0 0.0002; 0000001800 2023-12-31 0/0 0.4410; 0000001961 2023-12-31 1/1 0.8612) | identical rows, predictions and probabilities | 0 |
| Baselines | dummy-majority 0.6229 | identical | 0 |
| `results_summary.csv` written by cell 29 | 9 rows | **byte-identical to the staged CSV** (md5 `a0ea50e9…`) | 0 |
| Figures fig01/fig02 regenerated | 2 PNGs | **both md5-identical to the project figures/** | 0 |

  Unlike some earlier projects, **this project reproduces bit-for-bit locally**: no
  version effect is detectable anywhere — every printed number, every figure byte, and
  the written CSV are identical to the stored run. The XGBoost headline is therefore a
  genuine, exactly reproducible computation on this machine and library stack — and, per
  Phase 2, a genuine computation of a **leaking** feature set.

### What the re-execution verified — and the in-process cross-check

- **Verified (nbclient):** all 32 cells run to completion from a clean kernel with 0 errors;
  every printed number reproduces the stored transcript (30/32 cells byte-identical, 2
  differing only in a printed path); the XGBoost headline, CV folds, threshold sweep,
  feature importance and demo are genuine computations, not literals; both figure PNGs
  regenerate byte-identically; the written `results_summary.csv` is byte-identical to the
  staged one; the demo reproduces row-for-row.
- **Cross-checked in-process (cells 0–28 + selection models):**
  `verify_selection_models.py` executes the original notebook's cells 0–28 in-process
  (same code, same order) in **17.6 s with 0 errors**, producing X_train (100,868 × 102)
  and X_test (20,787 × 102) with the stored split and class shares, and then retrains
  LR/RF/LightGBM (§3). The dataset claims in the stored outputs were additionally verified
  by independent recomputation in Phase 2.
- **Original-file integrity:** md5s recorded BEFORE any run in `working/65/pre_run_md5.txt`
  (original + github notebooks, both `results_summary.csv`, README.md, REPORT.md) and
  verified AFTER every run in `working/65/post_run_md5.txt`: **all 6 files OK,
  byte-identical**. The notebook writes only `results_summary.csv` into the scratch dir in
  these runs (figures are `plt.show()` inline outputs, not `savefig` files).

## 2. Issue table (cell-by-cell)

Severity: **Critical** = the central claim is wrong; **Major** = wrong numbers or a broken
central claim; **Minor** = real defect with small or bounded effect; **Info** = observation /
limitation, no code change needed.

| # | Cell(s) | Original code (essence) | Problem | Correction | Test result |
|---|---|---|---|---|---|
| C-01 | 23–24, 26 | Cell 24: `sigc = sig_a2.groupby(["cik","period_end"]).agg(sig_rows=("metric","size"), mean_competing=(...,"mean"), mean_distinct=(...,"mean"))`, merged onto the modelled rows for the **same** (cik, period_end); cell 26 puts all three in `num_features` (importance 0.3411 / 0.0740 / 0.0622) | **CRITICAL — point-in-time leakage.** The features count signal rows for the period being predicted. A signal row exists precisely where a value was re-reported or amended, so the features are only fully observable after the restatement process — and the target is defined from the same rows (cell 23: material = \|pct\|≥1% and \|chg\|≥0.1% of scale). Phase 2 proved: P(restated=1\|sig_rows>0)=0.6101 vs 0.0000 given sig_rows=0; 100% of positives have sig_rows>0; the sig_rows>0 rule alone scores 0.772. The PIT filter would change sig_rows for only 2.1% of periods, so the leak is structural, not a late-filing artefact. Two aggravations: (a) cell 23 dedups signal rows by `latest_filed_date` keep-last, i.e. the *latest* (post-restatement) filing decides which row survives; (b) `mean_competing`/`mean_distinct` are NaN for all 57,581 sig_rows=0 rows and `prep()` fills them with the train median — a value computed from signal rows — so no-signal rows are imputed as if they had typical signal-row counts. The headline 0.8627/0.9438 therefore measures, in large part, the restatement process itself. | **Fixed in corrected notebook:** the cell-24 aggregation and merge are removed; the three features are dropped from `num_features` (28 → 25 numeric, 102 → 99 total). | Corrected run: **XGBoost test 0.7921 (was 0.8627, −0.0706), ROC-AUC 0.8500 (−0.0938), F1 0.7264 (−0.1050), val 0.7672, train 0.7954** — identical to the 65-A cleaned headline on every reported number (§4). All four models drop 4.8–7.1 pts; XGBoost stays best. `rest_prev1` becomes the top feature (0.4698). |
| C-02 | 29 | `selection = pd.DataFrame([{9 rows of literals}])`, then `selection.to_csv("results_summary.csv")` | **MAJOR — hard-coded result literals.** 54 numbers (9 rows × 6 metrics, incl. the dummy row) are written into the staged `results_summary.csv` without being computed by this notebook. The 6 LR/RF/LightGBM rows (36 values) come from the selection run (`cells65.py` pilot + `pilot_stdout.txt`), and even the 2 XGBoost rows — although computed two lines above in `results` — are re-stated as literals in the table, so a stale literal would silently override the computed value. A reader re-running the notebook cannot reproduce 6 of its 9 CSV rows from the notebook alone. The literals were **verified accurate** (§3: 36/36 at 4 dp, plus all 3 train accuracies vs the pilot log), so this is provenance, not fabrication — but the notebook must compute what it reports. | **Fixed:** LR / RF / LightGBM training cells from `cells65.py` (same hyperparameters) are inserted as corrected cells 28/29/31; the selection table is built from computed `results` only (`pd.DataFrame(results)`). | Corrected run cells 28–31 train all three models in-notebook and the corrected `results_summary.csv` contains all 9 computed rows; independent verification §3: all 36 literals match recomputation exactly. |
| C-03 | 29 | `print("no model reached 90% test accuracy; XGBoost is kept as the best honest model with test accuracy 0.8627")` | **Minor — hard-coded headline literal in a print.** The value is correct for the leaking set and is also printed from the computed table above, but the sentence embeds the literal, so it would go stale if the model changed — and in the corrected notebook it would have printed the leaking headline over the cleaned numbers. | **Fixed:** print uses the computed best test row (`best_row["accuracy"]`) and names the best model. | Corrected run cell 32 prints "best honest model is XGBoost (test) with test accuracy 0.7921" — the computed cleaned value. |
| C-04 | 29 | `best = xgb` — best model chosen by position, not by score | **Minor — selection by position, not by score.** In the original, XGBoost is also the max by test accuracy (0.8627 vs LightGBM 0.8623), so no numeric effect — but the intent ("best model") is not what the code computes, and in the corrected run the margin is larger (0.7921 vs 0.7875) yet still decided by fiat. | **Fixed:** `best = {...}[best_row["model"]]` where `best_row = max(test rows, key=accuracy)`. | Corrected run best = XGBoost (test) by computation, not by position. |
| C-05 | 29 | `print("XGBoost time-series CV ROC-AUC folds:", ...)` | **Minor — hard-coded model name in the CV print.** The CV is run on `best`, which is no longer necessarily XGBoost after the C-04 fix. | **Fixed:** print uses `best_row["model"]`. | Corrected run prints "XGBoost (test) time-series CV ROC-AUC folds: [0.8426, 0.8326, 0.8172] mean: 0.8308". |
| C-06 | 3 | `print("dataset companies per manifest: 16918")` — literal, not computed | **Minor — hard-coded computed value in a print.** The reference shape (16,918, 6) is printed one line above from the data, but the manifest count is a literal; it is correct (manifest `company_count` 16918), so no numeric effect. | Not changed (accurate; a manifest read would be cosmetic). | — |
| C-07 | 0 | `from sklearn.preprocessing import StandardScaler, OneHotEncoder` / `from sklearn.pipeline import make_pipeline` — imported but unused in the final notebook (StandardScaler/make_pipeline are used only in the pilot LR pipeline) | **Minor — dead imports that misdescribe the pipeline.** REPORT §5 step 15 originally described a pipeline with scaling that the final notebook does not use; the verification log already had that REPORT text rewritten. The dead imports are the code-side residue of the same confusion. | Not changed in the corrected notebook (LR cell reuses the imports legitimately — see below). | In the corrected notebook, `StandardScaler`/`make_pipeline` are now genuinely used by the inserted LR cell, so the imports are no longer dead. |
| C-08 | 29 | `cross_val_score`-equivalent manual loop with `TimeSeriesSplit(n_splits=3)` on train sorted by `pyear` only; pipeline-equivalent `prep()` fit on train | **Info — CV design is essentially correct.** Time-based splits, no random KFold, no `train_test_split`, no scaler fit before CV (medians/bounds/encoder are fit on train only, cell 26); CV is on train only. One weakness: the CV rows are sorted by `pyear` only, so within a year the order is by CIK, not by exact `period_end` date — the folds are year-blocked rather than strictly chronological. No numeric effect is claimed; per-fold values are reported. | Not changed. | CV folds [0.9577, 0.9460, 0.9391] / mean 0.9476 — reproduced exactly. Corrected CV (best model): [0.8426, 0.8326, 0.8172] / mean 0.8308 — identical to 65-A's 0.8308 ± 0.0104. |
| C-09 | 26 | `medians`, `bounds`, `enc` computed on `train` only; `log_value`-style centring not present; `prep()` applied identically to val/test | **Info — no split leakage through preprocessing.** Train-only statistics; test rows are winsorised/imputed/encoded with train values. | Not changed. | — |
| C-10 | 29 | Threshold sweep over [0.3…0.7] on **val only**; headline kept at the standard 0.5 threshold; test-at-best-threshold reported separately (0.8665 leaking / 0.8060 cleaned) | **Info — threshold discipline is correct.** The sweep does not touch test for selection, and the headline does not cherry-pick the best threshold. | Not changed. | Leaking sweep identical on re-execution; cleaned sweep best 0.7 → val 0.8017, test 0.8060. |
| C-11 | 31 | Demo: first 3 distinct test CIKs in test order (`test` is sorted by cik, period_end) | **Info — demo is deterministic and reproduced exactly.** Same 3 rows in the original and corrected runs (3/3 correct in both; probabilities change: 0.0002/0.4410/0.8612 → 0.0555/0.4803/0.7020). The demo rows are all from the earliest test CIKs, so it is a convenience sample, not a representative one — a limitation, not a defect. | Not changed. | — |
| C-12 | 29/32 | Corrected `results_summary.csv` is written from unrounded floats, while the staged original CSV carries 4-dp rounded literals | **Minor (corrected notebook only) — cosmetic precision change.** The corrected CSV's values are the same numbers at full precision (e.g. XGB test 0.7920815894… vs staged-style 0.7921). | Not changed; noted here so Phase 12/22 rounds the staged corrected CSV to 4 dp for consistency. | — |
| C-13 | 1 | `find_file()` includes the absolute path `/home/hatch/workspace/kaggle-original/65-sec-fundamentals/data` as a fallback | **Info — portability note.** The notebook runs as stored only on Kaggle (first candidate) or on this machine (absolute fallback); on any other machine the relative `data/` candidate must exist. Acceptable for this audit; the re-execution relied on the absolute fallback. | Not changed. | Scratch run resolved the absolute path (the only output difference, §1). |
| C-14 | 20, 30 | `plt.show()` inline figures only; no `savefig` — the 2 staged PNGs are the stored inline outputs | **Info — figures regenerate from code, not from displayed output.** Both PNGs regenerate byte-identically on re-execution (§1); the corrected fig01 (ratio heatmap, unaffected by the fix) is also byte-identical, and fig02 (importance) differs as expected (new top features). | Not changed. | Original: fig01 `fa6bf326…`, fig02 `41d035a3…` md5-identical. Corrected: fig01 identical; fig02 `8265a5a6…` (38,391 B). |

**Issue counts:** Critical 1 (C-01); Major 1 (C-02); Minor 6 (C-03, C-04, C-05, C-06, C-07, C-12);
Info 6 (C-08, C-09, C-10, C-11, C-13, C-14). Total 14 issues.
Hard-coded result literals found: 54 numbers in cell 29 (C-02) + 1 headline literal (C-03),
all fixed in the corrected notebook. No manually inserted outputs found (all stored outputs
are genuine execution transcripts; the original and github notebooks are byte-identical files).

## 3. What the re-execution did and did not verify / selection-model verification

- **Verified (nbclient, §1):** the XGBoost headline (cells 28–29) as executed by a clean
  kernel — test 0.8627 / ROC-AUC 0.9438 / F1 0.8314, CV folds, threshold sweep, confusion
  counts, feature importance and demo all reproduce exactly. No headline number rests on
  stored outputs alone any more — but the headline is the **leaking** headline (C-01).
- **Selection-model verification (independent re-execution of the C-02 literals):**
  `working/65/verify_selection_models.py` executes the original notebook's cells 0–28
  in-process (17.6 s, 0 errors), then trains LR / RF / LightGBM with the exact
  hyperparameters from the pilot build script `cells65.py` (LR: StandardScaler pipeline,
  balanced, C=1.0, max_iter=2000; RF: 300 trees, depth 8, min_samples_leaf 20,
  balanced_subsample; LGBM: 300 iters, 31 leaves, lr=0.05, balanced; all seed 42) and
  compares all 6 metrics × val/test against the staged `results_summary.csv`. Log:
  `working/65/phase3_selection_check.log`; results: `working/65/phase3_selection_check.json`.
  **All 36 values match exactly at 4 dp (delta 0 on every metric), and all 3 train
  accuracies match the pilot log:**

| Model | Train | Val acc | Val ROC-AUC | Test acc | Prec | Rec | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8242 | 0.8180 | 0.8954 | 0.8209 | 0.7465 | 0.7950 | 0.7700 | 0.8988 |
| RandomForest | 0.8574 | 0.8061 | 0.9294 | 0.8208 | 0.6890 | 0.9570 | 0.8012 | 0.9366 |
| LightGBM | 0.8960 | 0.8589 | 0.9457 | 0.8623 | 0.7742 | 0.8963 | 0.8308 | 0.9437 |

  Conclusion: the cell-29 literals are accurate transcriptions of a real model-selection
  run, not fabrications. C-02 is a provenance defect (the final notebook does not compute
  them), now fixed by retraining them in the corrected notebook — and the corrected run's
  numbers provide a second, in-notebook verification of the same hyperparameters on the
  cleaned feature set.

## 4. Corrected notebook

- **File:** `~/workspace/master-research-audit/working/65/65-corrected.ipynb` (35 code cells,
  0 markdown, 0 comments, 0 docstrings — verified programmatically with `tokenize` + `ast`;
  no stored outputs yet — it is the clean pre-execution source). Clean pre-execution source
  preserved as `reexec_corr/65-corrected-run.ipynb` by the runner. Builder:
  `working/65/build_corrected.py`.
- **Fixes applied (2 cells changed + 3 cells inserted, nothing else):**
  1. **Cell 24 (C-01):** the same-period signal-feature aggregation (`sigc`) and merge are
     removed; the print now states the three features were dropped as leaking.
  2. **Cell 26 (C-01):** `num_features` drops `sig_rows`, `mean_competing`, `mean_distinct`
     (28 → 25 numeric; 102 → 99 total features — matching 65-A's "features: 99").
  3. **Cells 28–29, 31 (C-02):** LR / RF / LightGBM training cells from `cells65.py`,
     updating (not resetting) `results`/`train_acc`.
  4. **Cell 32, ex-cell 29 (C-02/C-03/C-04/C-05):** selection table from computed `results`
     only; verdict print uses the computed best test accuracy and names the best model;
     `best` = max test accuracy; CV print uses the best model's name.
- **What was deliberately NOT changed:** the target definition and its materiality rule
  (the target is what it is; the leak is in the features, and 65-A's correction is the
  feature drop); the split (train ≤2020 / val 2021–22 / test 2023–25); the `prep()`
  routine (train-only medians/bounds/encoder); the XGBoost hyperparameters; the
  TimeSeriesSplit(3) design (C-08 — correct); the threshold sweep on val only (C-10);
  the demo code (C-11); the Agg/`plt.show()` figure pattern (C-14). `n_metrics_reported`
  was **not** replaced with its PIT version: the PIT rebuild changes 0 rows (Phase 2),
  so the replacement would be a no-op, and keeping the original feature keeps the
  corrected notebook a minimal diff from the original.
- **Corrected re-execution:** `~/workspace/venv_nb/bin/python run_corrected.py` (nbclient,
  same scratch setup as §1, fresh `reexec_corr/` dir). **Runtime 91.7 s. 0 errors, 35 cells,
  execution counts 1–35 sequential, no stderr warnings.** Log:
  `working/65/phase3_reexec_corrected.log`.
- **Corrected-run results (diff vs the original re-execution) — exact agreement with 65-A:**

| Model | Orig test acc | Corrected test acc | Δ | Orig CV ROC-AUC | Corrected CV ROC-AUC | Orig test ROC-AUC | Corrected test ROC-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.8627 | **0.7921** | **−0.0706** | 0.9476 | 0.8308 | 0.9438 | **0.8500** |
| LightGBM | 0.8623 | 0.7875 | −0.0748 | — | — | 0.9437 | 0.8489 |
| Logistic Regression | 0.8209 | 0.7727 | −0.0482 | — | — | 0.8988 | 0.8325 |
| RandomForest | 0.8208 | 0.7685 | −0.0523 | — | — | 0.9366 | 0.8456 |

  Corrected XGBoost: train 0.7954, val 0.7672 / ROC-AUC 0.8236, test precision 0.7211 /
  recall 0.7317 / F1 0.7264 / avg precision 0.7897; train–test gap 0.0033. Corrected
  LightGBM: train 0.8059, val 0.7611, test F1 0.7238. Corrected CV folds (best model,
  XGBoost): [0.8426, 0.8326, 0.8172], mean 0.8308 — **identical to 65-A's reported
  0.8308 ± 0.0104**. Corrected top-15 importances are **identical to 65-A's cleaned top 15**
  (rest_prev1 0.4698, rest_count_prev3 0.0917, n_metrics_reported 0.0586, n_missing_fin
  0.0535, sic2_60 0.0499, …). Corrected demo 3/3 with the same rows (CIK 0000001750 /
  0000001800 / 0000001961; P 0.0555 / 0.4803 / 0.7020). Corrected fig01 md5-identical to
  the project figure; fig02 differs as expected. Corrected `results_summary.csv` (in
  `reexec_corr/`) has all 9 rows computed; baselines identical to staged.
- **Reading the corrected headline:** dropping the three same-period signal features costs
  XGBoost 7.06 points of test accuracy and 0.0938 of ROC-AUC. The honest corrected number
  is therefore **0.7921 / 0.8500, not 0.8627 / 0.9438** — and the correction is confirmed
  twice over: this audit's corrected notebook and the independent 65-A Step 0 retrain agree
  on every reported number (test/val/train accuracies, ROC-AUCs, F1s, CV mean, top-15
  importances). The feature story changes with it: `rest_prev1` (legitimate past
  information, Phase 2 P2-9) becomes the dominant feature at 0.4698, and the financial
  ratios remain minor (best ratio `curr_ratio_o` 0.0072). The ranking does **not** change:
  XGBoost stays best on test accuracy, unlike Project 64 where the correction flipped the
  winner. The 90% gate is still not reached (best 0.7921), so the honest-ceiling discussion
  stands — only the ceiling is 7 points lower than reported. The corrected model still
  beats the sig_rows>0 single-feature rule (0.7921 vs 0.772) and the dummy baseline
  (0.6229) by a real margin, which is the honest effect size for Phases 5/6.

## 5. Open items for later phases

1. Phase 12/22: rewrite REPORT §7/§8 and the README so the headline is the cleaned
   0.7921/0.8500, with the leaking 0.8627/0.9438 presented only beside the leak audit;
   correct the "signal is in the filing" narrative (§4/§7 of REPORT), which currently
   celebrates `sig_rows` (0.3411) as the key finding — that finding was the leak.
2. Phase 5/6: use the corrected headline to judge the model; add CIs / repeated seeds and
   a per-year test breakdown (the val positive-rate dip, 0.2979 vs test 0.3771, and the
   threshold transfer val 0.7 → test 0.8060 cleaned); PIT-test `n_missing_fin` (Phase 2,
   P2-10 open item); consider the strict-PIT-history lower bound (65-A: 0.6757/0.8034)
   and the rest-prev1-only rule (0.7953 — above the full cleaned model) as baselines the
   cleaned model must be compared against.
3. Phase 12/22: round the corrected `results_summary.csv` to 4 dp for consistency with the
   staged format (C-12); add the licence line once the licence is resolved (Phase 2, P2-6).
4. Phase 4: the novelty claim ("first ML model on this dataset", "first point-in-time
   restatement benchmark with a strictly time-based split") needs re-examination now that
   the benchmark is shown not to be point-in-time — the "strictly time-based split" wording
   is true of the split and false of the features.
5. The 65-A journal report inherits the inflated mean_competing/mean_distinct univariate
   AUCs (Phase 2, P2-2) — flag for the 65-A audit when it reaches Phases 7/8/12.

---
*Phase 3 code audit complete. Original notebook and all original files verified byte-identical
after every run (6/6 md5 OK, see §1). All hard-coded literals in the original were verified
accurate (§3) before being fixed in the corrected notebook. Corrected notebook executed cleanly
(35 cells, 91.7 s, 0 errors); corrected headline XGBoost 0.7921 / ROC-AUC 0.8500 — exact
agreement with the 65-A cleaned headline on every reported number (see §4).*
