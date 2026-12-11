# Phases 9+10 — Domain Review & Statistical Robustness — Project 65: SEC Fundamentals — Predicting SEC Restatements from Fundamentals

- **Date:** 8 Dec 2026
- **Worker:** Phases 9+10 worker (parent coordinator 0eb536b7)
- **Scope:** Phase 9 domain-expert review (what the cleaned numbers mean for
  classifying whether a US public company's annual filing was materially
  restated, and what they do not mean for fraud detection, misstatement
  detection, investment advice, or any deployed audit/screening tool) and
  Phase 10 robustness/sensitivity (error analysis, per-class CIs, calibration,
  test-selection quantification, the drop-ratios significance test, validation
  design, open items, verbatim overreaching sentences in REPORT.md/README.md).
- **Sources read first:** `audit_logs/audit_log_65.md` (Phases 1–6);
  `working/65/phase2_dataset_audit.md`; `working/65/phase3_code_audit.md`;
  `working/65/phase4_novelty.md`; `working/65/phase5_6_model_validation.md`;
  `backups/kaggle-original/65-sec-fundamentals/github/REPORT.md` (full text);
  `backups/kaggle-original/65-sec-fundamentals/github/README.md` (full text);
  `backups/kaggle-original/65a-sec-restatement-journal/report.md` (65-A journal
  paper — used only to check the two 65-A wordings this phase cites, never
  re-litigated); `working/64/phase9_10_domain_robustness.md` (structure pattern).
- **Machine discipline:** all new numbers below come from (a) the Phase 5+6
  stored test predictions (`phase5_6_predictions.npz` — audit-computed refits
  of all four models on the cleaned features, verified against the stored
  confusion matrices) joined to `phase5_6_test_frame.csv` covariates
  (alignment asserted in the script: frame predictions match the stored
  predictions for all four models, n = 20,787); (b) Wilson CIs and bootstrap
  CIs computed in this phase (2,000 resamples for F1, 400 for AUC, seed 42;
  5,000 resamples for the test-selection bootstrap, seed 42; 10,000 resamples
  for the drop-ratios paired bootstrap, seed 7); (c) one new refit pair
  (full vs drop-ratios / drop-growth XGBoost, seed 42, corrected-notebook
  settings, cells 0–27 executed in-process exactly as in phase5_6_a.py) for
  the drop-ratios significance test only. **No notebook was re-executed; no
  original file was modified; nothing was sent to Kaggle/GitHub.**
  Analysis script: `~/workspace/master-research-audit/working/65/phase9_10_analysis.py`,
  log `phase9_10_analysis.log`, results `phase9_10_results.json`; refit
  script `phase9_10_dropratios.py`, log `phase9_10_dropratios.log`,
  results `phase9_10_dropratios_results.json`.
- **Headline verdict: the cleaned model is a history-driven restatement
  sorter that cannot see a first-time restatement coming — it scores 0.7921
  test accuracy (n = 20,787; Wilson 95% CI 0.787–0.798; ROC-AUC 0.8500;
  F1 0.7264) only because it nearly always flags companies that restated
  last year (recall 0.992 on repeat restaters) while missing 84.5% of
  first-time restatements (recall 0.155, F1 0.216) and scoring below the
  majority baseline on those rows, it does not beat a one-feature
  prior-restatement rule on accuracy (0.7953 vs 0.7921), it is significantly
  worse than its own 85-feature ablation that drops the ratios (0.8015,
  McNemar p = 1.3e-12), its probabilities are miscalibrated by ~11 points
  (ECE 0.1087), and its headline sits 11.6 points above the only fully
  point-in-time number (strict-PIT bound 0.6757) — so it is a leakage-audited
  benchmark of a hard classification task, not a forecast, not a fraud or
  misstatement detector, and not a tool.**

## 0. Settled facts used as the starting point (Phases 2–6, not re-litigated here)

- Dataset Kaggle `darkmatternet/sec-company-fundamentals-ratios-restatements`
  (verified from the live Kaggle page, Phase 2); 16,918 registrants in the
  reference file; 230,187 annual rows; 138,673 modelled company-years
  (2009–2025) covering **15,006 distinct CIKs**; 49,471 positives (0.3567).
  Licence: **not stated anywhere** (Phase 2 P2-6; 65-A's "U.S. Government
  Works" is an unattributed assertion).
- **The leak (proven, reproduced exactly):** P(restated = 1 | sig_rows > 0) =
  0.6101 (n = 81,092) vs 0.0000 (n = 57,581); 100% of positives have
  sig_rows > 0; the sig_rows > 0 rule alone scores 0.772 accuracy.
  Leaking headline XGBoost test 0.8627 / ROC-AUC 0.9438 / F1 0.8314; val
  0.8550; CV ROC-AUC 0.9476. The leak is structural (target and features
  built from the same signal rows) and a PIT filter cannot fix it (keep
  share 0.9813; only 2,889 of 138,673 periods change).
- **Cleaned headline (65-A, reproduced exactly in Phases 3 and 5+6):**
  XGBoost test **0.7921** / ROC-AUC **0.8500** / F1 **0.7264**; val 0.7672;
  train 0.7954; CV ROC-AUC 0.8308 (folds 0.8426, 0.8326, 0.8172);
  LightGBM test 0.7875; rest_prev1 importance 0.4698 first; demo 3/3
  (P 0.0555 / 0.4803 / 0.7020).
- Phase 5+6: independent refit reproduces the corrected run exactly (max abs
  delta 0.0000 on all 48 metric values). Check 1 **FAILS** — selection by
  test accuracy; CV ranking would pick LightGBM (0.8318) over XGBoost
  (0.8308); val ranking agrees with test. Wilson XGB test acc [0.7865,
  0.7975]; bootstrap 1k reproduces 65-A CI exactly [0.7864, 0.7980]. Seed
  stability XGB 0.7919 ± 0.0010; LightGBM seed-invariant. McNemar XGB vs
  LGBM p = 0.0002 (accuracy) but F1 paired-bootstrap CI [−0.0003, +0.0055]
  includes 0. Calibration Brier 0.1598, ECE 0.1087 (over-predicts in every
  bin below 0.86). Per-year: val dip is a regime shift (2021 pos 0.2848 /
  acc 0.7543; 2022 0.3120 / 0.7810; 2018–2022 block 0.28–0.33 vs 0.39–0.44
  in 2011–2017); test 2023 0.7818 / AUC 0.8256, 2024 0.7809 / 0.8408, 2025
  0.8166 / 0.8889 (2025 pulls the pooled headline up). Per-group: weak
  where it must rank from financials alone (rest_prev1 = 0 rows ROC-AUC
  0.6806; smallest-asset quartile 0.7546; OTC 0.7843); strong for repeat
  restaters and large firms. rest-prev1-only rule beats the full model on
  accuracy (0.7953 vs 0.7921, McNemar p = 0.076, not significant); the
  model's edge is ranking (AUC 0.8500 vs 0.7744) and F1 (+0.0090, CI
  excludes 0). Strict-PIT bound 0.6757 / 0.8034 (timing shares 69.81% /
  66.82% / 48.99%, median lag 362 days). n_missing_fin PIT CLEAN (0 /
  138,673 rows change). Ablations reproduce 65-A exactly: drop history
  0.5745 / 0.7126; drop ratios 0.8015 / 0.8480 (improves accuracy); drop
  growth 0.7954 / 0.8506; ratios only 0.5676. Panel overlap: 81.6% of test
  rows are train CIKs. 90% gate correctly applied (not reached). Issues
  Phases 5+6: 0 critical, 5 major, 8 minor.
- Phase 4: NOVELTY NARROWED — "first point-in-time restatement benchmark
  with a strictly time-based split" NOT defensible (history features
  post-dated; strict-PIT bound 0.6757 / 0.8034 is the only fully
  point-in-time number); surviving novelty: leak measurement + proof a PIT
  filter cannot fix it, cleaned benchmark with partial Beneish (0.3987) /
  Dechow (0.4901) comparators, strict-PIT bound, as-filed reconstruction;
  "first ML model on restatements" FALSE (Dutta et al. 2017); "first
  time-based split" FALSE; 22 banned claims.
- 65-A journal paper (report.md/docx/pdf from one source; verification_log
  145/145 PASS; zip 1,012,180 B) is verified, not re-litigated — except the
  two wordings this phase cites: 65-A §31/§95 states the headline model "is
  selected on validation accuracy" while the code selects on test accuracy
  (Phase 5+6 M1; carried as D65-15), and 65-A §22 calls the threshold sweep
  "a gain available to a deployed screener" (see §2.2 item 7).

---

# PART A — PHASE 9: DOMAIN REVIEW

## 1. Domain verdict (one sentence)

**On 138,673 modelled US company-years (2009–2025) from the SEC Company
Fundamentals dataset, after dropping the three same-period signal features
that leak the target, an XGBoost classifier scores 0.7921 test accuracy
(n = 20,787; Wilson 95% CI 0.787–0.798; ROC-AUC 0.8500; F1 0.7264) on
classifying whether an annual filing was materially restated — a
leakage-audited benchmark whose entire accuracy comes from prior restatement
history (it catches 99.2% of repeat restaters and misses 84.5% of first-time
restaters, does not beat the one-feature prior-restatement rule on accuracy,
and is significantly worse than its own ratio-free ablation), and not a
forecast, not a fraud or misstatement detector, not investment advice, and
not a deployable audit or screening tool, because the target is a material
revision of a filed number — not fraud, not an error the model can explain —
and the headline history feature is post-dated in 69.81% of flagged rows.**

## 2. What 0.7921 / 0.8500 actually mean

### 2.1 What they mean — as a restatement-classification task

- The task the numbers describe is: *given a company-year's as-filed
  financial values, its filing history and its size/sector, predict whether
  any of 10 core metrics was later materially revised* (the ≥1% + ≥0.1%-of-
  scale rule, tested against alternatives before it was fixed — REPORT.md
  §4 item 3, verified in Phase 2). The cleaned XGBoost does this at 0.7921
  on the test set (n = 20,787) with F1 0.7264 and ROC-AUC 0.8500. The three
  numbers agree in the way a binary classifier's should when the classes
  are imbalanced in test (positive rate 0.3771) and the per-class errors are
  not (§3): accuracy 0.7921 and F1 0.7264 differ by 6.6 points, while
  ROC-AUC 0.8500 sits 5.8 points above accuracy — the AUC is a ranking
  measure across all thresholds, and the 0.5-threshold errors that dominate
  the confusion matrix (§3) do not show up in it. The honest headline
  format is: "test accuracy 0.7921 (n = 20,787; Wilson 95% CI 0.787–0.798);
  F1 0.7264 (bootstrap 95% CI 0.719–0.734); ROC-AUC 0.8500 (bootstrap 95%
  CI 0.845–0.856); per-class F1 0.73 (restated) – 0.83 (not restated);
  strict-PIT lower bound 0.6757 / 0.8034".
- The ordering of difficulty is stable across all four models: the restated
  class is the weak class for every cleaned model (recall 0.732–0.773 vs
  not-restated recall 0.766–0.829), and the per-group ordering is stable too
  (repeat restaters best, first-time restaters worst, large firms best,
  small firms worst — §3.2). That stability across four classifiers is a
  robust finding — it survives the model choice, while the headline accuracy
  and the model ranking do not (XGB vs LGBM F1 CI includes 0; CV ranks LGBM
  first).
- The ablation (Phase 5+6 §5.6, significance added in this phase, §14.3)
  gives the mechanism: dropping history collapses accuracy to 0.5745 —
  below the majority baseline — while dropping ratios *improves* it to
  0.8015 (significant, McNemar p = 1.3e-12). The model is, in domain terms,
  mostly a **prior-restatement repeater detector with a size adjustment** —
  which is exactly what the group means show (restated periods are larger
  companies, REPORT.md §6, and the size gradient in §3.2 runs 0.7250 to
  0.8415 across asset quartiles).
- The 0.7921 is 16.92 points above the majority baseline (0.6229) and 1.68
  points *below* the rest-prev1-only rule's val accuracy and 0.32 points
  below its test accuracy — the honest comparator is the rule, not the
  majority baseline, and against the rule the model adds ranking
  (ROC-AUC +0.0756) and F1 (+0.0090), not accuracy (§3.4, §10).
- F1 must lead, not accuracy (§7): accuracy (0.7921) is flattered by the
  repeat-restater rows (34.7% of test at F1 0.8716) and by majority-class
  tracking in the no-history rows (accuracy 0.7978 there with F1 0.2156),
  while F1 (0.7264) weights the restated class at full weight and therefore
  carries the first-time-restatement failure (§3.1).

### 2.2 What they do NOT mean

1. **No fraud claim is supportable.** The target is a material revision of
   any of 10 core metrics — a change between the as-filed and the latest
   value. It lumps together error corrections, reclassifications, changes in
   accounting principle and irregularities with no way to separate them
   (Phase 4 §3.8: Hennes et al. 2008 show errors and irregularities behave
   differently; no 8-K Item 4.02 validation exists in the local data).
   Beneish's M-score was built to flag earnings manipulators among AAER
   enforcement cases and Dechow's F-score to predict material accounting
   misstatements — neither was designed for this broad target, which is why
   their partial scores score 0.3987 / 0.4901 here (Phase 4 §3.7: the
   comparison tests the computable components on a mismatched target, not
   the full published scores). A model that predicts "this filing was later
   revised" cannot say "this filing is fraudulent", "this company manipulates
   earnings", or "this is a misstatement". **Positive finding: no fraud,
   manipulation, "detects misstatements" or enforcement wording appears
   anywhere in REPORT.md or README.md** — the Phase 4 banned claims on
   fraud detection are absent from the report. The overreach in the report
   is elsewhere (§17).
2. **No misstatement-detection claim is supportable.** Same target, same
   reason: a material revision is not a misstatement, and the project never
   validates the target against any external misstatement ground truth
   (AAER, 8-K Item 4.02, restatement announcements). The 65-A §9 framing
   ("Financial restatements are the observable trace of unreliable
   reporting") is a motivation, not a validated equivalence.
3. **No investment-advice claim is supportable.** The project contains no
   market data — no post-filing prices, no returns, no portfolio. A
   restatement classifier cannot say whether a stock is a buy, whether the
   market moved after a restatement, or whether avoiding flagged companies
   would make money. No returns, profit or "trading signal" wording appears
   in REPORT.md or README.md. The final paper should still carry an
   explicit not-investment-advice disclaimer, because "restatement risk"
   language is easily misread as a stock screen.
4. **No audit-tool or deployed-screener claim is supportable.** The model
   has never been deployed, has no threshold/utility analysis for any
   operating point, is miscalibrated by ~11 points (§13), and its headline
   rests on post-dated history (69.81%). REPORT.md §7.2's "the safer
   direction for a screening task" (§17, O-16) and 65-A §22's "a gain
   available to a deployed screener" both lean into deployment framing the
   evidence does not support. The only honest use is a benchmark for this
   dataset.
5. **No claim about *why* a company restates.** Whether a company restates
   depends on audit findings, internal-control failures and management
   decisions that no filed number can see (REPORT.md §8 says this correctly).
   The model uses filing history and size; it cannot distinguish an error
   correction from an irregularity, and its first-time-restatement errors
   (§3) are consistent with exactly that blindness.
6. **No claim about what a company will do next.** The headline history
   feature is post-dated: 69.81% of rest_prev1 = 1 flags were filed after
   the current period's original filing date, and the strict-PIT refit
   gives 0.6757, 11.64 points below the headline. The 0.7921 is a
   time-split benchmark with final-status history, not a real-time forecast
   (§11.1). REPORT.md §3's "which company will restate next" (§17, O-28)
   is forecast framing the numbers do not support.
7. **No per-group generalisation claim.** The headline averages over a
   13.6-point accuracy spread across asset quartiles (0.7250–0.8415), a
   6.6-point spread across test years (0.7809–0.8166), and a first-time vs
   repeat restatement gap of 65.6 F1 points (0.2156 vs 0.8716). Any "the
   model" framing must carry the per-group table (§3.2, §12).
8. **No claim beyond 2009–2025, and no claim about companies it has not
   seen.** Single dataset, single time split, no external validation, no
   held-out-company split (81.6% of test rows are companies also in train).
   The model has never seen a filing from a company outside the 15,006
   modelled CIKs, and its 2021–2022 validation years are a low-rate regime
   (0.28–0.31) unlike the 2011–2017 block (0.39–0.44).

### 2.3 Is 0.7921 a plausible result for classifying restatements?

Yes — and the plausibility cuts both ways. A high-0.70s score is exactly
what a tree ensemble should reach on a binary label with a 0.3771 base rate
when one binary feature (prior-year restatement) carries most of the signal:
well above the 0.6229 majority baseline (the model adds real ranking signal
— ROC-AUC 0.8500 vs 0.7744 for the rule alone), well below the 90% gate (no
model in either feature version comes close), and almost exactly reproduced
by two independent routes (Phase 3 corrected run and the Phase 5+6 refit,
delta 0.0000 on all 48 metric values). Nothing about 0.7921 smells
fabricated: the train–test gap is 0.0033, CV agrees (0.8308), the 5-seed
mean is 0.7919 ± 0.0010, the per-class and per-group structure is stable
across all four models, and the ablation pattern (history dominates, ratios
hurt accuracy) is internally coherent. Plausibility is not verification of
the *papering* — the report's text overreaches in 28 sentences (§17) and
still headlines the leaking 0.8627 — but there is no internal reason to
disbelieve the cleaned headline's magnitude. The one number that would have
smelled wrong is the published 0.8627, and the audit has shown why: 7.06
points of it was the same-period signal leak, and the cleaned model catches
2,103 restatements fewer than the leaking model claimed (801 missed vs
2,103 missed) while raising only 165 more false alarms (2,054 vs 2,219) —
the leak had been doing the catching, not the model.

### 2.4 What it would take to claim anything about fraud, misstatement detection, or deployment

Five things, none of which exists, in increasing order of strength:

1. **A validated target.** Join the restatement labels to 8-K Item 4.02
   non-reliance disclosures (or AAER enforcement releases) so that the
   target can be split into error corrections vs irregularities vs
   reclassifications — the current target mixes them and no sentence about
   misstatement or fraud is writable until that split exists (Phase 4 open
   item 7).
2. **A fully point-in-time feature set.** Rebuild the history features from
   amendment filing dates (the strict-PIT variant, 0.6757) and re-run the
   whole comparison on it, so the headline is a real-time number rather
   than a bound beside a final-status number (§15).
3. **A held-out-company split and an external sample.** Score the model on
   companies never seen in training (81.6% of test rows are train CIKs now)
   and on a second dataset or a later filing cohort, before any claim that
   the model generalises beyond these 15,006 companies and these years.
4. **Calibration and a chosen operating point with a utility analysis.**
   Recalibrate (Platt/isotonic, fit on val), pick a threshold by an explicit
   cost ratio between a missed restatement and a false alarm, and report
   the error counts at that threshold — the current 0.5 rule is untuned and
   the probabilities are miscalibrated by ~11 points (§13).
5. **A deployment evaluation.** A prospective run on filings as they arrive,
   with the model's flags reviewed against the eventual restatement
   outcomes and the review cost measured — until that exists, "screening
   tool", "audit tool" and "deployed screener" are banned wordings (Phase 4
   §6), and REPORT.md §7.2 / 65-A §22 must be rewritten.

## 3. Per-class relevance — which confusions matter

Confusion matrices below are **verified** from the Phase 5+6 stored test
predictions (`phase5_6_predictions.npz`): the XGBoost matrix reproduces
Phase 5+6 §6.3 exactly (assert passed in the script), as do the LR/RF/LGBM
matrices against the Phase 5+6 refit. Rows = true class, columns =
predicted. Class 1 = restated, class 0 = not restated. Test supports:
not restated 12,948, restated 7,839 (positive rate 0.3771).

### 3.1 XGBoost test (n = 20,787; 4,322 errors, 20.8%) — verified

| True \ Pred | Not restated | Restated | Errors | Recall |
|---|---|---|---|---|
| Not restated (12,948) | **10,729** | 2,219 | 2,219 | 0.8286 |
| Restated (7,839) | 2,103 | **5,736** | 2,103 | 0.7317 |

| Class | Precision [95% CI] | Recall [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|
| Restated | 0.7211 [0.711, 0.731] | 0.7317 [0.722, 0.741] | 0.7264 [0.719, 0.734] |
| Not restated | 0.8361 [0.830, 0.842] | 0.8286 [0.822, 0.835] | 0.8324 |

**The error structure is nearly balanced in count and brutally asymmetric
in composition.** False alarms (2,219) outnumber misses (2,103) by only
1.06× — 51.3% vs 48.7% of all errors — so unlike Project 64 there is no
single dominant error cell to point at. The asymmetry is *where* the errors
live, not how many there are of each kind:

1. **The misses are almost all first-time restatements.** 2,060 of the
   2,103 misses (98.0%) are rows with rest_prev1 = 0 (§3.2): the model
   catches 377 of 2,437 first-time restatements and misses the other 2,060.
   A missed restatement is the failure that matters in every use the report
   gestures at — for an auditor screening filings, a missed restatement is
   an undetected reporting failure while a false alarm is a wasted review
   (65-A §22 states this cost ordering correctly) — and the model misses
   84.5% of the restatements that have no prior-year warning. The cleaning
   nearly tripled the misses (801 leaking → 2,103 cleaned) while false
   alarms rose only from 2,054 to 2,219: the leak had been doing the
   catching, not the model (§2.3).
2. **The false alarms are mostly repeat restaters that did not restate.**
   1,536 of the 2,219 false alarms (69.2%) are rows with rest_prev1 = 1:
   the model flags 92.8% of the rows whose history flag changes under the
   strict-PIT rebuild, and within rest_prev1 = 1 rows its specificity is
   0.2053 — it calls nearly every repeat restater a restatement (recall
   0.9920, precision 0.7772). One in four flags is wrong overall (flag
   precision 0.7211; 27.9% of the 7,955 predicted restatements are false
   alarms), which is acceptable for a triage list and unacceptable as an
   automated decision (65-A §22, quoted here because the arithmetic is
   right even though the deployment framing is not).
3. **The restated class is the weak class, but only just.** Recall 0.7317 vs
   0.8286, F1 0.7264 vs 0.8324 — the gap is real, not noise: the recall CIs
   ([0.722, 0.741] vs [0.822, 0.835]) do not overlap, and the F1 CIs do not
   overlap either. But the weakness is not a threshold problem: the model's
   predicted-positive rate (0.3827) almost exactly matches the true positive
   rate (0.3771), so no threshold shift fixes the composition — the model
   cannot separate first-time restaters from clean rows at any threshold
   (AUC 0.6806 within rest_prev1 = 0 rows).
4. **No class collapses — but "leans towards flagging" is barely true.**
   REPORT.md §7.2 says the model "leans towards flagging, which is the
   safer direction for a screening task" (§17, O-16). On the cleaned matrix
   the lean is 2,219 vs 2,103 — a 5.5% tilt, not a lean worth building a
   screening argument on — and the "safer direction" claim is a deployment
   claim for a use that has never been validated (§2.2 item 4).

### 3.2 All four models agree on the confusion structure (cleaned features)

| Model | Errors | False alarms | Misses | Ratio | Restated recall | Not-restated recall |
|---|---|---|---|---|---|---|
| XGBoost | 4,322 | 2,219 | 2,103 | 1.06× | 0.7317 | 0.8286 |
| LightGBM | 4,418 | 2,367 | 2,051 | 1.15× | 0.7384 | 0.8172 |
| Logistic Regression | 4,724 | 2,788 | 1,936 | 1.44× | 0.7530 | 0.7847 |
| RandomForest | 4,812 | 3,034 | 1,778 | 1.71× | 0.7732 | 0.7657 |

Every model misses fewer restatements than it false-alarms, and the
trade-off is a property of the task, not of XGBoost: RandomForest catches
the most restatements (recall 0.7732, 6,061 of 7,839) at the price of the
most false alarms (3,034; precision 0.6664), while XGBoost catches the
fewest (5,736) at the price of the fewest false alarms (precision 0.7211).
The paper reports neither trade-off, and its "best model" sentence (§7.1)
is written on accuracy alone (§7).

### 3.3 Per-year error structure — the regime shift, and the 2025 pull

| Year | n | Pos rate | Acc [95% CI] | F1 | ROC-AUC | Rule acc | Model − rule |
|---|---|---|---|---|---|---|---|
| 2023 | 7,544 | 0.3409 | 0.7818 [0.772, 0.791] | 0.6789 | 0.8256 | 0.7751 | +0.0067 |
| 2024 | 6,923 | 0.4118 | 0.7809 [0.771, 0.791] | 0.7201 | 0.8408 | 0.7799 | +0.0010 |
| 2025 | 6,320 | 0.3823 | 0.8166 [0.807, 0.826] | 0.7792 | 0.8889 | 0.8364 | −0.0198 |

Reading:

- **2025 pulls the pooled headline up.** Pooled 2023–2024 accuracy is
  0.7814 [0.775, 0.788], F1 0.7000, ROC-AUC 0.8330 — the headline
  (0.7921 / 0.7264 / 0.8500) sits 1.07 points of accuracy, 2.64 points of
  F1 and 1.70 points of AUC above the first two test years. The 2025
  accuracy CI [0.807, 0.826] does not overlap the 2023 CI [0.772, 0.791]
  or the 2024 CI [0.771, 0.791]: 2025 is a genuinely easier year for this
  model, not sampling noise. The pooled headline is therefore not
  representative of any single test year (Phase 5+6 m5, quantified here).
- **The model loses to the rule in the easiest year.** In 2025 the
  rest-prev1-only rule scores 0.8364 against the model's 0.8166 — the
  model's worst relative year is the year that flatters its absolute
  numbers. In 2023 and 2024 the model beats the rule by 0.67 and 0.10
  points respectively — neither gap is significant on its own (the pooled
  McNemar p = 0.076, Phase 5+6 §5.5).
- **The val dip is a regime shift, confirmed by the error structure.**
  The 2021–2022 validation years run at positive rates 0.2848 / 0.3120
  against 0.39–0.44 in 2011–2017 (Phase 5+6 §6.5), and the model's val
  accuracy (0.7672) sits below its test accuracy (0.7921) because the val
  regime is a low-rate regime, not because the split is broken. Two
  consequences carry into the final paper: (a) the threshold sweep's val
  gain does not fully transfer (best val threshold 0.7 lifts val by +0.0345
  but test by only +0.0139, Phase 5+6 §6.5); (b) a single pooled headline
  hides a restatement rate that moves by 15 points across the sample
  (0.28–0.44), so per-year reporting is mandatory, not optional.

### 3.4 Per-group error structure — where the model works and where it does not

| Group | n | Pos rate | Acc [95% CI] | F1 [95% CI] | ROC-AUC [95% CI] | Rule acc | Model − rule | Majority |
|---|---|---|---|---|---|---|---|---|
| rest_prev1 = 0 | 13,567 | 0.1796 | 0.7978 [0.791, 0.805] | 0.2156 [0.198, 0.234] | 0.6806 [0.669, 0.691] | 0.8204 | −0.0226 | 0.8204 |
| rest_prev1 = 1 | 7,220 | 0.7482 | 0.7813 [0.772, 0.791] | 0.8716 [0.865, 0.878] | 0.7426 [0.730, 0.756] | 0.7482 | +0.0331 | 0.7482 |
| rest_count = 0 | 10,666 | 0.1560 | 0.8154 [0.808, 0.823] | 0.1291 | 0.6607 | 0.8440 | −0.0286 | 0.8440 |
| rest_count = 1 | 4,232 | 0.4516 | 0.7330 [0.720, 0.746] | 0.7324 | 0.8094 | 0.7079 | +0.0251 | 0.5484 |
| rest_count = 2 | 2,899 | 0.5930 | 0.7209 [0.704, 0.737] | 0.7896 | 0.7657 | 0.6861 | +0.0348 | 0.5930 |
| rest_count = 3 | 2,990 | 0.8512 | 0.8615 [0.849, 0.874] | 0.9243 | 0.7037 | 0.8512 | +0.0103 | 0.8512 |
| NYSE | 5,683 | 0.4691 | 0.8096 [0.799, 0.820] | 0.7943 [0.782, 0.806] | 0.8659 [0.857, 0.876] | 0.8119 | −0.0023 | 0.5309 |
| Nasdaq | 9,242 | 0.3627 | 0.7969 [0.789, 0.805] | 0.7171 [0.705, 0.729] | 0.8473 [0.840, 0.856] | 0.7972 | −0.0003 | 0.6373 |
| OTC | 2,423 | 0.3009 | 0.7317 [0.714, 0.749] | 0.6007 [0.572, 0.628] | 0.7843 [0.766, 0.803] | 0.7338 | −0.0021 | 0.6991 |
| Exchange missing | 3,387 | 0.3206 | 0.7907 [0.777, 0.804] | 0.6864 [0.666, 0.709] | 0.8468 [0.834, 0.862] | 0.8045 | −0.0138 | 0.6794 |
| Assets Q1 (smallest) | 4,898 | 0.3003 | 0.7250 [0.712, 0.737] | 0.5831 | 0.7546 [0.738, 0.770] | 0.7470 | −0.0220 | 0.6997 |
| Assets Q2 | 4,897 | 0.3943 | 0.7513 [0.739, 0.763] | 0.6909 | 0.8050 [0.793, 0.818] | 0.7809 | −0.0296 | 0.6057 |
| Assets Q3 | 4,897 | 0.4051 | 0.8187 [0.808, 0.829] | 0.7678 | 0.8592 [0.848, 0.870] | 0.8127 | +0.0060 | 0.5949 |
| Assets Q4 (largest) | 4,897 | 0.4842 | 0.8415 [0.831, 0.852] | 0.8336 | 0.8984 [0.890, 0.908] | 0.8407 | +0.0008 | 0.5158 |
| SIC2 67 | 1,651 | 0.4088 | 0.7511 [0.730, 0.771] | 0.7206 [0.696, 0.745] | 0.8698 [0.853, 0.888] | 0.8449 | **−0.0939** | 0.5912 |
| SIC2 60 | 1,192 | 0.1158 | 0.9270 [0.911, 0.940] | 0.6813 | 0.8798 | 0.9161 | +0.0109 | 0.8842 |
| n_missing 13–24 | 3,052 | 0.1327 | 0.8830 [0.871, 0.894] | 0.5394 | 0.8598 | 0.8257 | +0.0573 | 0.8673 |

Reading:

- **The model is worse than doing nothing where it matters most.**
  Within rest_prev1 = 0 rows (65.3% of test) the model scores 0.7978
  against the majority baseline's 0.8204 — it *loses* 2.26 points to
  always predicting "not restated" — with F1 0.2156 and ROC-AUC 0.6806.
  Within rest_count = 0 rows it loses 2.86 points to the majority baseline
  (0.8154 vs 0.8440). The model's accuracy edge over the majority baseline
  exists only because the history rows carry it: the pooled +16.92 points
  over majority is a composition effect, not a uniform win. Any sentence
  that presents 0.7921 as "the model beats the baseline by 17 points"
  without the subgroup table is misleading (see §7).
- **The model's accuracy wins over the rule are confined to
  history-heavy rows.** It beats the rule only in rest_count 1/2/3
  (+0.0251 / +0.0348 / +0.0103), assets Q3/Q4 (+0.0060 / +0.0008) and
  n_missing_fin 13–24 (+0.0573, a majority-driven cell: F1 0.5394 there
  despite accuracy 0.8830). It loses to the rule in every no-history or
  ambiguous cell: rest_prev1 = 0 (−0.0226), rest_count = 0 (−0.0286),
  assets Q1 (−0.0220) and Q2 (−0.0296), exchange-missing (−0.0138), OTC
  (−0.0021), NYSE (−0.0023), Nasdaq (−0.0003). The financials do not add
  accuracy anywhere the history does not already point the same way.
- **SIC2 67 is the single worst cell.** Holding/investment offices
  (n = 1,651): the model scores 0.7511 against the rule's 0.8449 — 9.39
  points worse — while its ROC-AUC there is 0.8698, the second-best of the
  top six sectors. The ranking is fine and the 0.5 threshold is wrong for
  this sector: the model ranks 67-rows well and still calls them wrong.
  That is a threshold failure, not a feature failure, and it is the
  cleanest evidence in the project that a single global threshold is the
  wrong operating point (REPORT.md §10 item 4 proposes per-sector
  thresholds, correctly — but with stale error counts, §17 O-27).
- **The size gradient is steep and monotonic.** Accuracy 0.7250 → 0.7513 →
  0.8187 → 0.8415 and AUC 0.7546 → 0.8050 → 0.8592 → 0.8984 across asset
  quartiles; the Q1–Q4 AUC CIs ([0.738, 0.770] vs [0.890, 0.908]) do not
  overlap. Small companies are where first-time restatements live and
  where the model is weakest — the same rows an auditor would most want
  flagged.
- **OTC is the weakest exchange.** Accuracy 0.7317, F1 0.6007, AUC 0.7843
  (CI [0.766, 0.803], separated from NYSE [0.857, 0.876]) — the model loses
  to the rule there too, by 0.21 points. CBOE (n = 52) is not interpretable
  (accuracy CI [0.818, 0.970], AUC CI [0.542, 1.000]) and should be dropped
  from any per-exchange claim, not silently averaged in.

### 3.5 Which errors matter financially — and why neither maps to a trading loss

- **Misses (2,103) are the error a user would pay for, if anyone used
  this.** A missed restatement is a reporting failure the screen did not
  catch — and 98.0% of them are first-time restatements, the cases with no
  prior-year warning. The model's miss rate among true restatements is
  0.2683 overall but 0.8453 among first-time restatements and 0.0080 among
  repeat restaters: the headline miss rate hides a two-population story.
- **False alarms (2,219) are the error that contaminates a triage list.**
  27.9% of all flags are wrong; 69.2% of the false alarms are repeat
  restaters that did not restate this year — the model over-flags exactly
  the companies whose history looks worst. For an investor screening a
  portfolio, the 2,219 false alarms against 5,736 catches mean roughly one
  in four flags is wrong.
- **Neither maps to a trading loss, because there is no trade.** A false
  alarm is not a losing investment: no money is spent, no price is observed
  after the filing, and the filing's restatement status is already public
  by the time the model could score it. Any sentence that prices these
  errors — "false alarms would lose money", "the model would have avoided
  the bad stocks" — would be inventing a trading rule the project never ran
  and a returns series the project never measured. The honest financial
  statement is: *the error composition (98% of misses are first-time
  restatements) tells you the model's flags are least trustworthy exactly
  where a user would need them most, and that is where any future
  validation must start* (§2.4 item 1).

## 4. Confounds

### 4.1 The post-dated history — restated as a domain confound

The post-dated history is not only a validation defect (Phases 5+6 M3); it
is a domain confound: **the model's best feature is a look at the future
disguised as the past**. `rest_prev1` = 1 means "the previous period was
restated" — but the amendment that restated the previous period was filed
after the current period's original filing date in 69.81% of flagged rows
(66.82% on measured filing dates only; 48.99% on test alone), with a median
lag of 362 days. A forecaster standing at the current filing date would not
yet know the previous period had been restated in seven cases out of ten.
Two measurements in this phase sharpen the confound: (a) 3,874 test rows
(18.6%) change their rest_prev1 flag under the strict-PIT rebuild, and the
model scores 0.7393 on those rows against 0.8042 on unchanged rows — the
rows the model leans on hardest are the rows where its knowledge is most
borrowed from the future; on the changed rows the model flags 92.8% of rows
as restatements (specificity 0.2053) while catching 99.1% of the true ones
— it is nearly a "flag it if the history flag is on" rule on exactly the
rows where the flag is post-dated; (b) the strict-PIT refit (Phase 5+6
§6.4) bounds the effect at test 0.6757 / ROC-AUC 0.8034, 11.64 points below
the headline. The headline therefore sits between two honest bounds —
0.7921 with prior-period final status and 0.6757 with strictly knowable
history — and only the second is a real-time number. The final paper must
carry both numbers everywhere the headline appears.

### 4.2 The regime shift — the validation years are a different population

The 2018–2022 block runs at positive rates 0.28–0.33 against 0.39–0.44 in
2011–2017 (Phase 5+6 §6.5). The validation set (2021–2022, 0.2979) is drawn
from the low-rate regime and the test set (2023–2025, 0.3771) from a
higher-rate one, so the val→test gap (0.7672 → 0.7921) is a regime effect,
not a modelling achievement, and the threshold sweep's val gain (+0.0345
at 0.7) transfers only partially to test (+0.0139). The restatement rate
itself is the moving part: whether it reflects fewer restatements, slower
amendments, or a change in the filing environment is unmeasured in the
project — the rate is a property of the target-generating process, and no
model in the project explains it. A paper that reports one pooled headline
without the per-year table is reporting a number averaged over two regimes.

### 4.3 Panel overlap — the test set is mostly companies the model has seen

81.6% of test rows (5,844 of 7,267 test CIKs) belong to companies also
present in train (Phase 5+6 m6). Company-level generalisation is untested:
the model has seen most test companies' earlier filings, their sizes, their
sectors and their restatement histories. The per-group table (§3.4) is
therefore partly a within-company score, not an out-of-company score, and
the honest reading of 0.7921 is "the model recognises restatement patterns
in companies it mostly already knows". A held-out-company split is the
missing experiment (§15).

### 4.4 The size gradient — a confound twice over

Size is a feature (`log_assets`, importance 0.0191, 7th in the leaking
table) and a population marker: restated periods are larger companies
(median revenue $306.1M vs $133.8M, REPORT.md §6), the positive rate rises
from 0.3003 in Q1 to 0.4842 in Q4, and accuracy rises 11.65 points across
the same quartiles. The model is therefore partly a size sorter — large
companies restate more often and are easier to classify — and the size
gradient interacts with the history confound (large companies have longer
filing histories and more signal rows). The ablation shows dropping
size-sector costs only 0.04 points of accuracy (0.7917 vs 0.7921), so size
is not carrying the headline — but the *error structure* is size-structured,
and any deployment framing that ignores it would over-flag large firms and
under-flag the small firms where first-time restatements concentrate.

### 4.5 The target-definition lump — errors and irregularities in one label

The materiality rule (≥1% + ≥0.1% of scale) was tested against
alternatives (≥5% gives 17.96% positive; NI/revenue-only 15.06%;
amended-only 2.8%) but the model was never re-run on any alternative
target, so the headline's sensitivity to the target definition is
unmeasured (§11.3). More importantly, the target lumps what the literature
separates: Hennes et al. 2008 show errors and irregularities behave
differently, and this project's label cannot tell them apart. The error
analysis in §3 therefore cannot say whether the 2,103 misses are benign
error corrections or serious irregularities — the distinction that would
decide whether a miss is costly. That is a limitation of the *target*, not
of the model, and it bounds every cost statement in §3.5.

## 5. Scope, and the demo

- **15,006 companies modelled, 16,918 in the raw reference file, 17 years,
  1 split.** The modelled population is: US registrants with at least one
  core metric present, period-ends 2009–2025, as normalised from SEC
  filings. The 84,571 dropped rows (all 10 core metrics missing, 36.8% of
  the annual table) are uncharacterised (Phase 2 P2-3) — the modelled set
  is a selected subset, and REPORT.md never says who was dropped. No second
  dataset, no later cohort, no external validation. The model has never seen
  a filing from 2026 or later, from a dropped company, or from a market
  regime outside 2009–2025.
- **The demo is a 3-sample anecdote, and the cleaned demo is different
  numbers.** Original demo (REPORT.md §9): CIK 0000001750 P = 0.0002,
  CIK 0000001800 P = 0.4410, CIK 0000001961 P = 0.8612, 3/3. Cleaned demo
  (Phase 3, reproduced in Phase 5+6): same three rows, P = 0.0555 / 0.4803
  / 0.7020, still 3/3 — the same rows because they are the first three
  distinct test CIKs, all period-ends in 2023, and the second row's
  probability (0.4803) sits almost on the 0.5 threshold. The Wilson 95% CI
  on 3/3 is [0.44, 1.00] — the demo cannot measure anything, and REPORT.md
  §9's "3 of 3 correct sits close to the full-test accuracy of 0.8627" is
  wrong twice over: 3/3 = 1.000 sits 13.7 points *above* 0.8627 (and 20.8
  points above the cleaned 0.7921), and the 0.8627 it cites is the leaking
  headline (§17, O-25). The demo's only legitimate role is a plain display
  of three predictions, reported as it ran.

## 6. The "no overfitting" verdict's domain meaning

- **What "no overfitting" means here (cleaned):** XGBoost train 0.7954, CV
  0.8308, test 0.7921. Train–test gap 0.0033 — essentially zero — so the
  verdict is NOT OVERFIT by any rule (Phase 5+6 §6.6). CV–test gap 0.0192
  is small and in the expected direction for ranking (test AUC above CV,
  driven by the easier 2025 test year, §3.3). The cleaned headline is
  therefore an honest generalisation estimate *for this split*, not a
  memorisation artefact.
- **What the verdict does not cover.** The gap is small because the model
  is dominated by two binary history features (rest_prev1 importance
  0.4698): there is almost nothing to memorise. A near-zero train–test gap
  on a history-dominated model is evidence of a *ceiling*, not of capacity
  control — the model cannot overfit because it has almost nothing to fit
  beyond "did it restate last year". REPORT.md §8's "Verdict: no
  overfitting" (§17, O-20) states the verdict with the leaking numbers
  (train 0.8812 vs test 0.8627, gap 0.0186); the verdict direction survives
  the cleaning, but every number in it is the leaking model's, and the
  "Neither model is underfit: all four classifiers clear 0.82 test
  accuracy" sentence (O-21) is false on the cleaned numbers (best 0.7921;
  LR 0.7727, RF 0.7685).
- **Capacity ceiling vs data ceiling — still unseparated.** Two ceilings are
  conflated in REPORT.md §8 ("the honest ceiling"): a *model-family*
  ceiling (filing-time tabular features cannot see the auditor's judgement)
  and a *data* ceiling (post-dated history, no auditor/control data, no
  quarterly sequences, no market data). The ablations separate them
  partially: no feature group closes the gap to 90% (best honest
  combination 0.8015, the ratio-free model), so the ceiling is not a missing
  feature group — it is the task as defined. What would separate them fully
  is the §15 design's strict-PIT refit as the primary headline and the
  8-K-validated target (§2.4), neither of which exists.

## 7. Which metric should lead, and why

**F1 and ROC-AUC must lead together; accuracy must never lead alone.**

1. The classes are imbalanced in test (positive rate 0.3771) and the
   per-class performance is not (restated F1 0.7264 vs not-restated F1
   0.8324; restated recall 0.7317 vs 0.8286), and the cost of error is not
   equal across classes: a miss is costlier than a false alarm for the
   screening use the report gestures at (65-A §22). Accuracy weights the
   two classes by their test shares and hides the first-time-restatement
   failure; F1 (0.7264) weights the restated class at full weight, which
   matches the task ("catch restatements").
2. Accuracy is flattered by the repeat-restater rows and by
   majority-tracking: rest_prev1 = 0 accuracy 0.7978 with F1 0.2156;
   rest_count = 3 accuracy 0.8615 with the rule at 0.8512; n_missing_fin
   13–24 accuracy 0.8830 with F1 0.5394. In those cells accuracy is a
   majority/history echo, not a model measurement. F1 exposes all three.
3. ROC-AUC (0.8500) overstates the usable performance: it is a ranking
   measure across all thresholds, while the deployed rule is the 0.5
   threshold that produces 2,103 misses and 2,219 false alarms. SIC2 67's
   AUC 0.8698 against its 9.39-point accuracy loss to the rule is the
   cleanest demonstration: the model ranks 67-rows well and still calls
   them wrong at 0.5. AUC is a secondary, threshold-free diagnostic — never
   the headline, never the selection metric.
4. The 90% quality gate is a point-estimate statement, not a confidence
   statement: the cleaned best's Wilson interval tops out at 0.7975 —
   "90% not honestly reachable" is a confidence statement here, not just a
   point-estimate one (Phase 5+6 §6.3) — but the gate was evaluated on test
   accuracy (§14), which is the wrong set to gate on, and the "not
   reachable" claim is unscoped (Phase 4 banned claim; §17, O-3/O-24).
5. The honest headline format is: "F1 0.7264 (bootstrap 95% CI 0.719–0.734,
   n = 20,787); ROC-AUC 0.8500 (bootstrap 95% CI 0.845–0.856); test
   accuracy 0.7921 (Wilson 95% CI 0.787–0.798); per-class F1 0.73
   (restated) – 0.83 (not restated); strict-PIT lower bound 0.6757 /
   0.8034; per-year accuracy 0.781–0.817".

## 8. TRIPOD+AI / CLAIM-style standards check

This is a model-development report on a public filing collection, not a
clinical or financial-advice model — so TRIPOD+AI (2024) and CLAIM (2024)
apply by analogy, and the finance-specific half of the checklist (López de
Prado 2018 purged CV/embargo; returns-based evaluation) is the binding
standard for the economic claims. The distinction matters: the project
should not be failed for lacking a trading backtest it never claimed, but
it must not borrow financial credibility from checklist items it cannot
satisfy.

### 8.1 Reproducibility half — mostly met, with the defects already recorded

| Item (TRIPOD+AI / CLAIM) | Verdict | Evidence |
|---|---|---|
| Title/abstract identify model development, data, setting | Partial | REPORT §1/§2 state dataset, classes, split, metrics — but the abstract headlines the leaking 0.8627 (§17, O-2) and the title claims "only the numbers as originally filed, never the restated values" while the model uses same-period signal features (O-1) |
| Data source, eligibility, dates | Partial | Kaggle collection; 230,187 rows, 2009–2026 span; per-year counts reproduced exactly (Phase 2 §1) — but the 84,571 dropped rows are uncharacterised (P2-3) and the modelled set (15,006 CIKs) is never stated |
| Outcome definition | Partial in form, **not met in substance** | Materiality rule defined with a sensitivity analysis (REPORT §4 item 3, verified Phase 2) — but the target lumps errors, irregularities and reclassifications with no 8-K Item 4.02 validation (§4.5) |
| Predictors defined, timing, measurement | Partial | 102 features listed (REPORT §5 step 12); as-filed reconstruction counts reported — but the timing claim ("all from earliest values only", O-12) is false for the signal features and the history features are post-dated (M3) |
| Sample size / flow | Met | Full flow 230,187 → 223,244 → 138,673 → 100,868/17,018/20,787, replayed with 0 mismatches (Phase 2 §4) |
| Missing data | Partial | Key fields 0 missing after imputation; 96,710 rows have only 1 of 24 financial columns present — but REPORT §6 says "100% ready" (O-13) |
| Model development: algorithms, hyperparameters, tuning | Partial | All 4 models + hyperparameters stated; selection by **test** accuracy (M1) — the opposite of the clean procedure; no tuning is reported at all (hyperparameters are stated, not searched) |
| Internal validation | Partial | 3-fold TimeSeriesSplit on train only (correct); but single seed 42 for the headline; no validation-based selection; no purge/embargo gap; CV means only, no per-fold spread in the project (audit adds it) |
| Performance measures + uncertainty | Partial | Accuracy/precision/recall/F1/ROC-AUC reported; **no CIs in the project** (audit adds them: Phase 5+6 §6.3, §12 here); calibration absent from the project (audit-computed §13) |
| Code / data availability | Partial | Notebook + results CSV present; no model file in the project folder; data via Kaggle (public, licence unstated); staged `results_summary.csv` mixes computed and literal rows in the original (Phase 3 C-02, fixed in the corrected notebook) |
| Limitations disclosed | Partial | REPORT §8 discloses the sig_rows point-in-time risk honestly — but §§2/3/4/7/8 contain the 28 overreaching sentences catalogued in §17, and the per-group and calibration failures are undisclosed |

### 8.2 Finance-validity half — not met, and mostly not applicable to this design

| Item | Verdict | Evidence |
|---|---|---|
| Fraud / misstatement evaluation | **Absent** | No 8-K Item 4.02 or AAER validation of the target; the target is a material revision, not a misstatement (§4.5) |
| Returns / economic evaluation | **Absent** | No market data, no abnormal returns, no portfolio — the economic question is unanswered by design (Phase 4 verdict F: Weak) |
| Tradability / filing-date execution | **Absent** | A real-time score would have to be computed at the filing date; the headline history is post-dated in 69.81% of flagged rows (§4.1) |
| Purged CV / embargo | Partial | Time split + TimeSeriesSplit CV follow the walk-forward family (López de Prado 2018); no purge/embargo gap in the main split — the split is keyed on period-end, not availability date (Phase 4 §3.4) |
| Subgroup / fairness analysis (year, size, sector, history) | **Partially measurable now** | No subgroup analysis in the project; this phase supplies per-year (§3.3) and per-group (§3.4, §12) tables for the first time |
| Decision thresholds / utility / net benefit | Absent | No threshold analysis beyond the val-only sweep; the 0.5 rule is untuned; per-sector thresholds are proposed (§10 item 4) but the error counts cited are stale (O-27) |
| Failure / error analysis | Partial in project; now complete in audit | REPORT §7.2 gives the leaking confusion counts but calls the lean "the safer direction for a screening task" (O-16) and never names the first-time-restatement failure; this phase supplies the counts (§3) and all four matrices |
| Explainability | Weak | Gain-based importance only (and the published table is the leaking one); no SHAP/permutation importance, no per-group explanation, no calibration analysis — while the restatement-ML literature already uses SHAP alongside GBDT |
| Intended use, target population | Contradicted in framing, absent in substance | The report never claims investment advice or fraud detection (good) but never states an intended use either — "predicting whether a company will restate" (§1) is a task description, not a use case; the only honest use is a benchmark for this dataset |

**Net assessment:** as a *reproducible benchmarking report* the work is above
the field's median (exact counts, a disclosed PIT caveat, CV discipline, an
honest demo intent, no fraud or returns overreach); as a *financial or
audit model* it scores near zero on the validity half — which is fine,
because it is not one, provided the final paper says so in the same breath
as its numbers. The standards failure in the current REPORT.md is not the
absence of a backtest; it is that §§2/3/4/7/8 borrow absolute and
honest-evaluation language ("honest headline", "honestly evaluated", "never
the restated values", "no future information leaks into training", "100%
ready") while the headline itself is the leaking number and the evaluation
selected its winner on the test set.

## 9. Honest scope sentence (for the final paper)

> On the SEC Company Fundamentals, Ratios & Restatements dataset (16,918 US
> registrants in the reference file; 138,673 modelled company-years,
> 2009–2025, covering 15,006 companies), after rebuilding every financial
> value from its earliest as-filed signal value and dropping the three
> same-period signal features that leak the target — a company-year with no
> signal rows is never restated (0 of 57,581) while 61.01% of those with at
> least one are — an XGBoost classifier (300 trees, depth 4, learning rate
> 0.05) trained on period-ends up to 2020 with validation on 2021–2022
> scores 0.7921 test accuracy (Wilson 95% CI 0.787–0.798) and 0.7264 F1
> (bootstrap 95% CI 0.719–0.734), ROC-AUC 0.8500, on 20,787 company-years
> from 2023–2025, down from the leaking 0.8627 / 0.9438, while the prior
> period's restatement alone scores 0.7953, a strict point-in-time history
> sensitivity gives a lower bound of 0.6757 accuracy (ROC-AUC 0.8034), the
> model catches 99.2% of repeat restaters but misses 84.5% of first-time
> restatements, dropping the 14 ratio features improves test accuracy
> significantly to 0.8015, no model reaches 90%, and the model classifies
> whether a filing was materially revised rather than detecting fraud or
> misstatement, so it says nothing about whether any company manipulated
> its accounts or whether any stock is a buy.

---

# PART B — PHASE 10: ROBUSTNESS / SENSITIVITY

## 10. Error-analysis summary (detail in §3)

- **Errors are nearly balanced in count, not in composition.** XGBoost test:
  4,322 errors; false alarms 2,219 (51.3%) vs misses 2,103 (48.7%). The
  top error is a single population, not a single cell: first-time
  restatements missed (2,060 rows, 47.7% of all errors). Every model shows
  the same composition (misses concentrated in no-history rows; false
  alarms concentrated in repeat-restater rows), and the cleaning made it
  worse, not better: the leaking model missed 801 restatements, the cleaned
  model misses 2,103.
- **Errors flow downhill into the history flag.** The model leans on
  rest_prev1 whenever a row is ambiguous: within rest_prev1 = 1 rows it
  flags 92.8% of the PIT-changed rows and catches 99.1% of true
  restatements at the cost of 1,536 false alarms; within rest_prev1 = 0
  rows it flags almost nothing (predicted-positive rate 0.0781) and catches
  15.5%. The lean is a property of the features and the labels, not of
  XGBoost — RandomForest is the extreme (recall 0.7732, precision 0.6664).
- **Errors concentrate in the weak groups and the hard years.** Small firms
  (Q1 accuracy 0.7250, AUC 0.7546), OTC (0.7317 / 0.7843), SIC2 67 (model
  9.39 points below the rule), and the 2023–2024 test years (accuracy
  0.781) are where the failure lives; large firms (Q4 0.8415 / 0.8984) and
  2025 (0.8166 / 0.8889) are where the headline is earned.
- **No error is a labelling error on the available evidence.** The one
  measured label-definition risk (the target lumps errors, irregularities
  and reclassifications, §4.5) is unmeasured, not zero: no 8-K Item 4.02
  validation exists, so the true label-error rate for the *fraud /
  misstatement* reading of the target is unknown and unbounded by this
  audit (§11.3). The 4,322 errors are genuine model errors on the given
  labels. What the project never did: no error review of individual
  filings, no sampled manual review of the missed first-time restatements,
  no analysis of whether errors track auditor identity or internal-control
  weaknesses (no such fields exist), no per-sector threshold analysis
  (REPORT.md §10 item 4 proposes it with stale counts), no SHAP/permutation
  explanation of *which* features drive the first-time-restatement misses.
  The 99-feature model could be partly learning "which company this is"
  rather than "which filing" — measured as an opportunity (§4.3, 81.6%
  panel overlap), not yet tested as a mechanism.

## 11. Sensitivity and worst-case bounds

### 11.1 The measured timing mechanism — the strict-PIT floor

The only *measured* mechanism that can deflate the headline is the
post-dated history (§4.1), and it is bounded by refit, not by argument
(Phase 5+6 §6.4, reproduced exactly):

| Floor | Accuracy | ROC-AUC | F1 | Reading |
|---|---|---|---|---|
| Headline (final-status history) | 0.7921 (16,465/20,787) | 0.8500 | 0.7264 | As measured |
| Strict-PIT history (amendment filed on or before the current filing date) | **0.6757** | **0.8034** | 0.6503 | **Hostile floor for the measured mechanism** — the only fully point-in-time number |
| Drop history entirely (97 features) | 0.5745 | 0.7126 | 0.6057 | Below the majority baseline (0.6229) — the history features carry almost all the accuracy |
| History only (2 features) | 0.7953 | 0.8039 | 0.7174 | Ties the one-feature rule on accuracy; the other 97 features add ranking, not accuracy |

So the coherent worst case for the *measured* timing mechanism is: **the
headline can be deflated by 11.64 points of accuracy (to 0.6757) by
removing information a real-time forecaster would not yet have** — and the
ranking survives better than the accuracy (ROC-AUC 0.8034 vs 0.8500). This
is the opposite of Project 64's label-noise story (where the measured
mechanism moved nothing): here the measured mechanism moves the headline by
a sixth of its value, and the paper must carry the bound beside the
headline, not in a caveat three sections later. The floor is a *lower*
bound in the strict sense: the strict-PIT rebuild counts a prior
restatement only when its amendment was filed on or before the current
period's original filing date, using the measured median 73-day lag where a
current period has no signal rows — a conservative reconstruction, and the
true real-time number lies between 0.6757 and 0.7921, not above 0.7921.

### 11.2 The drop-ratios bound — the headline model is not the best of its own ablations

The 99-feature headline model is significantly worse on accuracy than its
own 85-feature ablation (§14.3). The bound this sets is: **the best
honest model already measured on this split scores 0.8015, not 0.7921** —
and the 0.7921 is therefore not the ceiling of the cleaned feature set,
only the score of the unpruned one. The bound is test-measured, so adopting
the 85-feature model as the new headline on this evidence alone would
repeat the test-selection defect (M1) — the correct response is a
validation-based pruning study (§15), not a headline swap.

### 11.3 What cannot be bounded at all: target definition + ordinary mislabelling

- **Target-definition sensitivity** (unmeasured): the materiality rule was
  tested against alternatives (≥5% → 17.96% positive; NI/revenue-only →
  15.06%; amended-only → 2.8%) but the model was never re-run on any
  alternative target. The headline's sensitivity to the target definition
  is therefore unknown, and the 0.7921 is a number about *this* rule, not
  about "restatements" in general. A reader who prefers the ≥5% rule has
  no number at all.
- **Error vs irregularity mixture** (unmeasured): the target cannot
  separate error corrections from irregularities (§4.5). If irregularities
  are the subpopulation a user cares about, the headline's relevance to
  them is unbounded — the 0.7921 could be entirely driven by benign error
  corrections, and no measurement in the project can rule that out.
- **Ordinary mislabelling** (unmeasured): a signal row recorded against the
  wrong period or metric, or a filer typo in the as-filed value, is
  unbounded — no regulator cross-check exists. The leak proof (P = 0.6101
  vs 0.0000) bounds the *same-period signal* mechanism only.
- **Sensitivity summary table**

| Sensitivity | Measurement | Effect on headline |
|---|---|---|
| Post-dated history, strict-PIT refit | 69.81% of rest_prev1 = 1 flags post-dated; median lag 362 days | **−11.64 points** accuracy (0.7921 → 0.6757); −4.66 points AUC |
| Drop history entirely | 2 features removed | −21.76 points accuracy (0.7921 → 0.5745, below majority) |
| Drop ratios (14 features) | Refit + McNemar, this phase | **+0.94 points** accuracy (0.7921 → 0.8015, p = 1.3e-12) |
| Drop growth (4 features) | Refit + McNemar, this phase | +0.33 points accuracy (0.7921 → 0.7954, p = 0.0034) |
| Test year (2025 vs 2023–2024 pooled) | Per-year table, this phase | 2025 alone: +3.52 points accuracy, +5.59 points AUC vs pooled 2023–2024 |
| Test-selection (see §14) | Winner's curse 0.0000; CV-selection cost 0.46 pts | Negligible in magnitude; the procedure is still wrong |
| Target definition (≥5% / NI-only / amended-only) | Rule tested, model never re-run | Unmeasured; no number exists for any alternative target |
| Error/irregularity mixture | No 8-K Item 4.02 validation | Unbounded; must be stated as a limitation |

## 12. Per-class confidence intervals and subgroup analysis

### 12.1 XGBoost per-class CIs (test n = 20,787) — Wilson z = 1.96; F1 bootstrap 2,000 resamples, seed 42

| Class | Support | Recall [95% CI] | Precision [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|---|
| Restated | 7,839 | 0.7317 [0.722, 0.741] | 0.7211 [0.711, 0.731] | 0.7264 [0.719, 0.734] |
| Not restated | 12,948 | 0.8286 [0.822, 0.835] | 0.8361 [0.830, 0.842] | 0.8324 |

Reading: on n ≈ 7,800–12,900 per class, one row is 0.008–0.013 points of
recall, and the intervals say so directly — the restated/not-restated
recall gap (0.732 vs 0.829) is 9.7 points with CIs that do not overlap: the
asymmetry is real, not sampling noise. The F1 CIs do not overlap either.
With n = 20,787 the headline is nailed down to ±0.55 points; the
uncertainty that matters is not sampling uncertainty but the subgroup
spread (§12.2–12.3), which the headline CI hides.

### 12.2 Per-class CIs, all models (cleaned features)

| Model | Restated recall [95% CI] | Not-restated recall [95% CI] | Restated F1 [boot CI] | Not-restated F1 | Accuracy [Wilson CI] |
|---|---|---|---|---|---|
| XGBoost | 0.732 [0.722, 0.741] | 0.829 [0.822, 0.835] | 0.726 [0.719, 0.734] | 0.832 | 0.792 [0.787, 0.798] |
| LightGBM | 0.738 [0.729, 0.748] | 0.817 [0.810, 0.824] | 0.724 [0.716, 0.732] | 0.827 | 0.787 [0.782, 0.793] |
| Logistic Regression | 0.753 [0.743, 0.762] | 0.785 [0.778, 0.792] | 0.714 [0.706, 0.722] | 0.811 | 0.773 [0.767, 0.778] |
| RandomForest | 0.773 [0.764, 0.782] | 0.766 [0.758, 0.773] | 0.716 [0.708, 0.724] | 0.805 | 0.769 [0.763, 0.774] |

Reading: every model's restated-recall CI sits below its not-restated
recall CI except RandomForest, whose two CIs overlap — RF is the most
balanced model on recall (0.773 vs 0.766) and the worst on precision
(0.666). The restated-F1 CIs of XGBoost and LightGBM overlap almost
entirely ([0.719, 0.734] vs [0.716, 0.732]): no per-class ranking *between
the top two models* is supportable beyond "LightGBM catches slightly more
restatements, XGBoost false-alarms slightly less". The LogReg/RF
restated-F1 CIs sit 1–2 points below, separated from the GBDTs — the gap
to the baselines is real but small.

### 12.3 Subgroup analysis — per-year and per-group (verified in this phase)

Per-year accuracy (XGBoost) with Wilson 95% CIs (§3.3): 2023 0.7818
[0.772, 0.791]; 2024 0.7809 [0.771, 0.791]; 2025 0.8166 [0.807, 0.826].
The 2025 CI does not overlap either earlier year — the year gap is real,
not sampling noise. Pooled 2023–2024: 0.7814 [0.775, 0.788].

Per-group accuracy (XGBoost) with Wilson 95% CIs and bootstrap AUC/F1 CIs
(§3.4, full table in `phase9_10_results.json`): rest_prev1 = 0 AUC 0.6806
[0.669, 0.691] vs rest_prev1 = 1 AUC 0.7426 [0.730, 0.756] — the CIs do not
overlap, so the ranking gap between first-time and repeat restaters is
real; assets Q1 AUC 0.7546 [0.738, 0.770] vs Q4 0.8984 [0.890, 0.908] —
likewise real; OTC AUC 0.7843 [0.766, 0.803] vs NYSE 0.8659 [0.857, 0.876]
— likewise real. No demographic, regime or auditor-level subgroup exists
in the data (Phase 2 §9), so no subgroup analysis beyond per-year,
per-group and per-sector is possible. The per-group table above *is* the
subgroup analysis the data supports.

## 13. Calibration (audit-computed — NOT project output; extended from Phase 5+6 §6.3)

**Status in the project: missing.** No predicted probabilities are saved in
the notebook's outputs beyond the three demo values, no log-loss, Brier
score, ECE, or reliability diagram exists in either notebook or in
REPORT.md. The numbers below are this phase's audit computation from the
Phase 5+6 stored refit probabilities on the test set (n = 20,787; the
Brier/ECE values reproduce Phase 5+6 §6.3 exactly). Reference point: a
constant base-rate prediction (0.3771) has Brier 0.2349; every model beats
that comfortably. XGBoost and LightGBM are equally (mis)calibrated —
calibration and accuracy agree that the two boosters are tied, which is
itself a reason the paper should report both.

| Model | Log-loss | Brier | ECE-10 | ECE-5 | Mean predicted P |
|---|---|---|---|---|---|
| XGBoost | **0.4904** | **0.1598** | **0.1087** | **0.1086** | 0.4857 |
| LightGBM | 0.4903 | 0.1600 | 0.1063 | 0.1063 | 0.4835 |
| Logistic Regression | — | — | — | — | — |
| RandomForest | — | — | — | — | — |

(Log-loss/Brier/ECE for LR and RF were not computed in this phase — the
stored probabilities exist in `phase5_6_predictions.npz` and the comparison
is a Phase 12 one-liner; the two boosters are the models the paper
selects between, and both are miscalibrated by the same ~11 points.)

Reliability detail — XGBoost, 10 bins (predicted P(restated) vs observed
restatement fraction; n per bin shown, so the reader sees n = 20,787
supports 10 bins comfortably):

| Bin (P(restated)) | n | Mean P | Observed | Gap (pred − obs) |
|---|---|---|---|---|
| [0.0, 0.1) | 1,519 | 0.0458 | 0.0178 | +0.0280 |
| [0.1, 0.2) | 1,214 | 0.1526 | 0.0675 | +0.0851 |
| [0.2, 0.3) | 3,229 | 0.2604 | 0.1378 | +0.1226 |
| [0.3, 0.4) | 4,417 | 0.3471 | 0.1976 | +0.1495 |
| [0.4, 0.5) | 2,453 | 0.4414 | 0.2756 | +0.1658 |
| [0.5, 0.6) | 840 | 0.5416 | 0.3750 | +0.1666 |
| [0.6, 0.7) | 613 | 0.6483 | 0.4356 | **+0.2127** |
| [0.7, 0.8) | 1,212 | 0.7597 | 0.6147 | +0.1450 |
| [0.8, 0.9) | 3,971 | 0.8561 | 0.8048 | +0.0513 |
| [0.9, 1.0] | 1,319 | 0.9190 | 0.9196 | −0.0006 |

Reading: **what ECE 0.1087 means for a probability claim is that a quoted
probability is wrong by ~11 points on average, and by up to 21 points in
the middle of the range.** A user told "70% chance of restatement" is
looking at a bin where the true rate is 61% ([0.7, 0.8): 0.7597 predicted
vs 0.6147 observed); a user told "45% chance" is looking at a 28% rate
([0.4, 0.5): 0.4414 vs 0.2756); a user told "15% chance" is looking at a
7% rate. Only the top bin is calibrated (0.9190 vs 0.9196). The ECE is
nearly binning-independent (ECE-5 0.1086 vs ECE-10 0.1087), so the
miscalibration is real, not a binning artefact. The Brier decomposition
sharpens the point: the reliability (calibration) component is 0.0150 —
9.4% of the Brier score 0.1598 — against an uncertainty term of 0.2349, so
calibration is a modest share of the *score* but a large share of what a
user would *read* from a probability: the model over-predicts in every bin
below 0.86, systematically, in the same direction. The final paper must
not quote raw predicted probabilities to users; a recalibration step (Platt
or isotonic, fit on val) and a reliability diagram are required before any
probability appears in print (Phase 12, D65-6).

Per-group calibration (ECE-10, XGBoost): rest_prev1 = 0 rows 0.1341 (mean
predicted 0.3136 vs observed 0.1796 — the model over-states first-time
restatement risk by 13.4 points on average, the worst-calibrated group in
the project); rest_prev1 = 1 rows 0.0612 (0.8091 vs 0.7482); 2023 0.1179
(0.4588 vs 0.3409); 2024 0.0738 (0.4838 vs 0.4118); 2025 0.1402 (0.5199 vs
0.3823 — the easiest year is also the worst-calibrated year, because the
model's mean prediction rises with the positive rate while its calibration
does not keep up). The calibration problem is therefore worst exactly where
the model is weakest (first-time restaters) and where the headline is
flattered (2025) — the two places a reader would most want to trust a
probability.

## 14. Test-selection effect — quantified

### 14.1 What happened

There is **no validation-based selection in this project.** The design is
train/val/test, but the corrected notebook (cell 32) selects the best model
by **test accuracy** (`best_row = max(test rows, key=accuracy)`) — the
winner is chosen by test accuracy, in code, explicitly — and the 90%
quality gate is evaluated on test accuracy too. The test set is therefore
spent twice: once to crown the winner and once to report its headline.
Phase 5+6 check 1 is a FAIL; check 5 is PARTIAL (CV is the only
independent validation, and it disagrees with test on the winner). The
65-A report (§31, §95) states the headline model "is selected on validation
accuracy" — a text/code mismatch for Phase 12 (D65-15): the val ranking
happens to agree with test (XGBoost first on both), so the *sentence* is
true of the val ranking and false of the code.

### 14.2 What the test-selection cost, in headline points

| Quantity | Value |
|---|---|
| Headline under test-selection (XGBoost) | 0.7921 |
| Headline under CV-selection (LightGBM, CV 0.8318 vs 0.8308) | 0.7875 |
| **Cost of the wrong selection rule, as measured** | **0.46 points (96 test rows)** |
| Headline under val-selection (XGBoost, val 0.7672 vs 0.7611) | 0.7921 (unchanged — val agrees with test) |
| Winner's-curse bound, had selection been by test (paired bootstrap, 5,000 resamples, seed 42) | **0.0000 points** on accuracy; 0.00002 points on F1 |
| Bootstrap resamples where some *other* model beats XGBoost on test accuracy | **0.0%** (0 of 5,000) |
| Bootstrap resamples where some *other* model beats XGBoost on test F1 | **4.0%** (202 of 5,000) |
| Seed range for XGBoost test accuracy (Phase 5+6 §5.7) | 0.0027 — smaller than the XGB–LGBM gap (0.0046) |

Reading: the procedure is wrong and the outcome, this time, is barely
affected — because the top two models are separated by more than the
bootstrap noise on their paired difference (McNemar p = 0.0002; the
paired-bootstrap accuracy CI [0.0022, 0.0069] excludes 0), XGBoost is the
argmax in all 5,000 resamples, so picking the max of the four models
overfits the test set by exactly nothing measurable (winner's curse
0.0000), and the CV-selection headline differs from the test-selection
headline by only 0.46 points (96 rows). Both facts must be stated
together: a 0.0000-point bound does not excuse test-based selection, it
only bounds its damage here. The reported Wilson interval [0.7865, 0.7975]
is therefore optimistic by at most ~0.00 points — negligible against the
interval's own ±0.55-point width, and negligible against the 13.6-point
asset-quartile spread and the 11.64-point strict-PIT gap, which are the
uncertainties that actually matter for this headline. What the bound does
*not* cover: the selection among the four models is only one use of the
test set — the 90% gate, the threshold sweep's test reporting, and this
audit's own ablation comparisons (including §14.3) also look at test, and
each such look spends a little more of the holdout.

### 14.3 The drop-ratios gain is significant — new in this phase

The Phase 5+6 ablation reported the point estimates (drop ratios 0.8015 vs
full 0.7921) without a significance test and did not claim an improvement
(m7). This phase tests it: XGBoost refit on the 85-feature ratio-free set
(seed 42, corrected-notebook settings) reproduces 0.8015 / 0.8480 / 0.7330
exactly, and the paired comparison against the full 99-feature model gives
**McNemar p = 1.3e-12** (281 vs 476 discordant test rows), paired-bootstrap
accuracy CI **[+0.0068, +0.0119]** and F1 CI **[+0.0035, +0.0097]** — both
exclude 0. The gain is real: the 14 ratio/Beneish/TATA features *hurt*
accuracy by 0.94 points and *hurt* F1 by 0.66 points, at a cost of only
0.20 points of ROC-AUC (0.8480 vs 0.8500). Drop-growth is also significant
on accuracy (+0.0033, McNemar p = 0.0034, boot acc CI [+0.0012, +0.0056])
but not on F1 (CI [−0.0007, +0.0049] includes 0). **What this means for
the "financials add value" story:** the story is inverted on accuracy —
the financial ratios subtract accuracy and add only ranking (AUC +0.0020
for the full set vs ratio-free). The honest statement is: *after the leak
is removed, the financial ratios carry ranking signal but no accuracy; the
model's accuracy comes from history and size-sector alone.* Two cautions:
(a) the gain was found by looking at test — adopting the 85-feature model
as the new headline on this evidence alone would repeat M1 (D65-19); the
pruning decision belongs to a validation-based study (§15); (b) the
ablation is single-seed (seed 42) — the seed sd for XGBoost test accuracy
is ±0.0010, far smaller than the +0.0094 gain, so seed noise cannot explain
it, but a repeated-seed ablation is still owed (Phase 12, D65-19).

### 14.4 What the 90% test gate cost (the real selection effect)

The gate (REPORT §5/§8: kept models must clear 90% on the held-out test)
cost nothing in the kept-model decision — no model clears 90% in either
feature version, so the gate retains the best honest model and reports it
as-is, exactly as the fallback prescribes. But the gate's *framing* cost is
real: it is evaluated on the test set, so the gate itself is a second use
of test data for a decision, and it presents "90% not honestly reachable"
as a property of the task when it is a property of these features on this
2009–2025 sample (Phase 4 banned claim; §17, O-3/O-24). The honest
correction (Phase 12) is a validation split or CV-based selection, with the
test set touched once for the final report and the gate evaluated on
validation — the design in §15.

### 14.5 What the flaw costs the paper

The paper *can* present 0.7921 / 0.7264 as approximately unbiased estimates
of the selected model's performance — the winner's-curse bound is 0.0000
points and the CV–test gap is small (0.0192). What it cannot present is
(a) "XGBoost is the best model" as an established result (F1 CI includes 0
for the XGB–LGBM gap; CV ranks LightGBM first; P(other beats XGB on F1) =
4.0%); or (b) the 0.7921 as the product of a clean selection procedure (it
is the max of four models on the same set it is reported on); or (c) the
99-feature set as the right feature set (its own ratio-free ablation beats
it significantly). The fix is the design in §15.

## 15. Validation-split / nested-CV design (NOT executed — design only)

A design that would fix the test-based selection (M1), the unmeasured
strict-PIT headline, the untested ratio block, the missing held-out-company
split, the unmeasured target-definition sensitivity and the missing
calibration together, in one paragraph: freeze the current time split
(train ≤ 2020, validation 2021–2022, test 2023–2025) and carve the
selection split out of train — fit on period-ends up to 2018, selection on
2019–2020 (a full two years, ~27,000 rows, large enough for per-year and
per-group selection on both regimes) — then run a 3-fold TimeSeriesSplit CV
on the fit set with preprocessing refit inside every fold (fixing the
pre-fit CV caveat, m2, delta −0.0002) and select by selection-set F1
(primary) with ROC-AUC as secondary, never by test, across the four current
models plus a mandatory ratio-pruning arm (full 99 vs ratio-free 85 vs
growth-free 95, each at 3 seeds — the §14.3 gains must be re-won on the
selection set, not on test) and a mandatory strict-PIT-history arm (history
features rebuilt so a prior restatement counts only when its amendment was
filed on or before the current period's original filing date, reported as
the primary headline with the final-status number as the upper bound);
score every arm per year and per group (rest_prev1 0/1, asset quartile,
exchange, SIC2 top 6) with Wilson CIs on the selection set; add a
held-out-company arm (a random 20% of train CIKs held out entirely, scored
once) to measure company-level generalisation; add a target-definition arm
(re-run the selected configuration on the ≥5% rule and the NI/revenue-only
rule) so the headline's sensitivity to the materiality rule is measured
rather than asserted; recalibrate the selected model on the selection set
(Platt and isotonic, pick by Brier) and report ECE-10/ECE-5 with a
reliability diagram; then refit the selected model on fit + selection and
evaluate *once* on the locked test set, reporting F1 (primary), ROC-AUC,
accuracy, per-class F1 with bootstrap CIs, the per-year and per-group
tables, and calibration from the stored probabilities, with the 90% gate
evaluated on the selection set rather than the test set and all models
test-evaluated and reported — and what this design does not fix is the
error/irregularity lump (needs 8-K Item 4.02 data, §2.4 item 1), the
single-sample scope (needs a later filing cohort), and the first-time
restatement problem itself (needs auditor/control data no filing carries).

## 16. Open items (Phases 9+10; D65-* are new, others carried)

| # | Item | Owner phase |
|---|---|---|
| D65-1 | **Major — REPORT.md headlines the leaking 0.8627 / 0.9438 (§§2/7/8/9 + README).** Rewrite every headline number to the cleaned XGBoost 0.7921 (F1 0.7264, ROC-AUC 0.8500), with LightGBM at 0.7875 and the 0.8627 disclosed as same-period-signal-inflated with the leak audit beside it. | Phase 12 / 22 |
| D65-2 | **Major — "no future information leaks into training" / "never the restated values" / "all from earliest values only" false as implemented** (§§1/2/4/5; P2-1/M3). Rewrite every occurrence to the leak-audited wording with the strict-PIT bound (0.6757) beside the headline. | Phase 12 / 22 |
| D65-3 | **Major — REPORT.md §7.3/§3 importance story is the leaking model's** (sig_rows 0.3411 first, history 0.5858). Replace with the cleaned top-15 (rest_prev1 0.4698 first) and delete sig_rows from every importance claim. | Phase 12 / 22 |
| D65-4 | **Major — the drop-ratios gain is significant (new in this phase).** The 85-feature model beats the reported 99-feature model by +0.94 points accuracy (McNemar p = 1.3e-12) and +0.66 points F1. Run the validation-based pruning study (§15); do not swap the headline on test evidence. | Phase 12 |
| D65-5 | **Major — per-group failures unreported** (first-time restaters recall 0.155 / F1 0.216, model below majority baseline; Q1 assets 0.7250; OTC 0.7317; SIC2 67 model 9.4 pts below the rule). Add the §3.4/§12.3 per-group table to the report; scope every "the model" sentence to carry it. | Phase 12 / 22 |
| D65-6 | **Major — calibration absent from the project; audit adds it (§13).** ECE 0.1087; worst in first-time rows (0.1341) and 2025 (0.1402); no probability may be quoted before recalibration + a reliability diagram. | Phase 12 |
| D65-7 | **Major — selection by test, no validation-based selection** (M1 carried; quantified in §14: cost 0.46 pts under CV selection, winner's curse 0.0000). Implement the §15 design; re-crown the best model under CV/selection-set selection. | Phase 12 |
| D65-8 | Minor — "90% was not honestly reachable" unscoped (§§2/8). Scope to "with these as-filed features on this 2009–2025 sample". | Phase 12 / 22 |
| D65-9 | Minor — "first model on this dataset" lacks the dataset-date qualifier (§§2/4/9); Kaggle Code-tab live-browser check still pending (Phase 4 open item 1). Add "(dataset published August 2026)" everywhere; do the Code-tab check. | Phase 12 / 22 |
| D65-10 | Minor — "random splits" blanket claim about the literature false (§§2/4; Bao 2020, Zavitsanos 2021, Filfilan 2026 evaluate forward in time). Narrow to Dutta et al. 2017. | Phase 12 / 22 |
| D65-11 | Minor — demo 3/3 presented as representative (§9); Wilson CI [0.44, 1.00]; cleaned probabilities 0.0555/0.4803/0.7020. Rewrite §9 from the cleaned demo; label it an anecdote. | Phase 12 / 22 |
| D65-12 | Minor — "100% ready" (§6) overstates (96,710 rows have only 1 of 24 financial columns present; P2-3). Qualify to the key fields after imputation. | Phase 12 / 22 |
| D65-13 | Minor — modelled set is 15,006 CIKs, never stated; "16,918 registrants" elides raw vs modelled (P2-3 carried). State the modelled coverage wherever 16,918 appears. | Phase 12 / 22 |
| D65-14 | Minor — §7.2 "safer direction for a screening task" is deployment framing without any deployment validation. Rewrite as a cost-ordering statement with the §3.5 scope note. | Phase 12 / 22 |
| D65-15 | Minor — 65-A report §31/§95 states selection on validation accuracy while the code selects on test accuracy (M1 carried; text/code mismatch). Fix the 65-A text in Phase 12/22. | Phase 12 / 22 |
| D65-16 | Minor — §7.4 threshold-sweep numbers are the leaking model's (val 0.8741, test 0.8665). Replace with the cleaned sweep (val 0.8017, test 0.8060 at 0.7). | Phase 12 / 22 |
| D65-17 | Info — no fraud/misstatement/returns/profit/investment-advice wording found in REPORT.md or README.md (positive finding, §2.2). Add an explicit not-investment-advice and not-a-deployment disclaimer anyway, because "restatement risk" and "screening task" language invite misreading. | Phase 22 |
| D65-18 | Info — REPORT.md §8's PIT caveat is a genuine strength (it flags the sig_rows risk before the audit) — but its rest_prev1 half ("legitimate past information") is wrong and its "required next step" (the PIT audit) has now been done. Update the caveat, do not delete it. | Phase 12 / 22 |
| D65-19 | Info — drop-growth gain is also significant on accuracy (p = 0.0034) but not on F1; the ratio-free and growth-free gains are single-seed. A repeated-seed (3–5 seeds) ablation on the selection set is owed before any feature is dropped. | Phase 12 |
| D65-20 | Info — per-year CIs new in this phase: 2025 [0.807, 0.826] vs 2023 [0.772, 0.791] do not overlap (m5 carried, quantified). The pooled headline is not representative of any single year; per-year reporting is mandatory. | Phase 12 / 22 |
| OI-21 | Carried: characterise the 84,571 dropped rows (P2-3); resolve the licence (P2-6); 8-K Item 4.02 validation (Phase 4 open item 7); re-verify Filfilan 2026 venue; read the Zavitsanos et al. 2025 survey before Phase 22. | Phase 12 / 22 |
| OI-22 | Carried: independent recomputation of the partial Beneish/Dechow baselines as this audit's own measurements (Phase 5+6 §5.8); LR/RF calibration comparison (one-liner from the stored probabilities, §13). | Phase 12 |
| OI-23 | Carried: held-out-company split for a company-level generalisation claim (m6); recalibration (Platt/isotonic, fit on val) before probabilities are quoted (M4); a feature-pruning study for the ratio block (m7, now D65-4). | Phase 12 |

## 17. Overreaching sentences in REPORT.md — quoted verbatim with section numbers

Method: every sentence below was read in the on-disk
`github/REPORT.md` and is quoted exactly; the "why it overreaches" column
cites the phase record that disproves or qualifies it. README.md repeats
eight of these (listed in the short table after O-28, not double-counted).
**28 sentences.**

**Positive finding first:** no fraud, manipulation, "detects
misstatements", returns, profit, "trading signal", investment-advice, or
"deployed audit tool" wording appears anywhere in REPORT.md or README.md
— the Phase 4 banned claims on fraud detection and investment advice are
absent from the report. The overreach is concentrated in the headline
numbers, the point-in-time wording, the §7.3 importance story, and the
unscoped 90% ceiling — not in financial advice the report never gives.
One further credit: REPORT.md §8's point-in-time caveat correctly flags
the sig_rows risk before any audit existed (D65-18) — its rest_prev1 half
is the part that is wrong (O-22).

| # | REPORT.md location | Verbatim sentence | Why it overreaches | Corrected wording |
|---|---|---|---|---|
| O-1 | §1 Title | "Predicting whether a US public company will materially restate a past annual filing — using only the numbers as originally filed, never the restated values." | "Never the restated values" is false for the model as built: sig_rows / mean_competing / mean_distinct are computed from the signals table for the same period and encode the outcome (Phase 2: P = 0.6101 vs 0.0000; 100% of positives have sig_rows > 0). | "Predicting whether a US public company's annual filing was materially restated — using the numbers as originally filed for the financial values, after removing the same-period signal features that encode the restatement itself." |
| O-2 | §2 Abstract | "Honest headline result: XGBoost test accuracy = 0.8627 (ROC-AUC 0.9438, precision 0.7741, recall 0.8978, F1 0.8314)." | The headline is the leaking number (Phase 2/3): the cleaned headline is XGBoost 0.7921 (ROC-AUC 0.8500, precision 0.7211, recall 0.7317, F1 0.7264). "Honest headline" attached to the leaking number is the report's central error. | "Corrected headline result: XGBoost test accuracy = 0.7921 (Wilson 95% CI 0.787–0.798; ROC-AUC 0.8500, precision 0.7211, recall 0.7317, F1 0.7264); the originally published 0.8627 / 0.9438 is disclosed as inflated by same-period signal features that leak the target." |
| O-3 | §2 Abstract | "That is a useful result, but 90% was not honestly reachable on this target: restatements depend on reporting decisions and filing history that the filed numbers only partly reveal, and the model beats the majority baseline (0.6229) by about 24 points." | Two faults: "90% was not honestly reachable on this target" is unscoped (Phase 4 banned claim — scoped: with these as-filed features on this 2009–2025 sample); the margin is the leaking one — cleaned: +16.92 points (0.7921 vs 0.6229). | "That is a useful result, but 90% was not honestly reachable with these as-filed features on this 2009–2025 sample: restatements depend on reporting decisions and filing history that the filed numbers only partly reveal, and the model beats the majority baseline (0.6229) by about 17 points." |
| O-4 | §2 Abstract | "This is the first machine-learning model built on this dataset: no prior notebook or published model exists on it, and the academic restatement-prediction literature works on different, much smaller samples with random splits." | "Random splits" is false as a blanket claim (Phase 4: Bao et al. 2020, Zavitsanos et al. 2021 and Filfilan 2026 all evaluate forward in time; only Dutta et al. 2017 uses random 10-fold CV); "first" needs the dataset-date qualifier (dataset published August 2026). | "This is the first machine-learning model built on this dataset (published August 2026): no prior notebook or published model exists on it, and the academic restatement-prediction literature works on different, much smaller samples, mostly with random splits (Dutta et al. 2017) though some evaluate forward in time (Bao et al. 2020; Zavitsanos et al. 2021)." |
| O-5 | §2 Abstract | "All features here are therefore rebuilt from earliest as-filed values (revenue's earliest value differs from the annual-table value in 68,237 rows; net income's in 55,774), and the strongest predictors turn out to be filing-history features, not financial ratios." | The first half is true for the financial values; the second half describes the leaking model — its strongest filing-history feature is sig_rows (importance 0.3411), the leak itself. On the cleaned model the strongest predictor is rest_prev1 (0.4698) and the history half is post-dated (strict-PIT bound 0.6757). | "All financial values here are therefore rebuilt from earliest as-filed values (revenue's earliest value differs from the annual-table value in 68,237 rows; net income's in 55,774), and the strongest predictors turn out to be filing-history features — the prior period's restatement above all — not financial ratios; the same-period signal features that first looked strongest were removed because they leak the target." |
| O-6 | §3 Gap | "The strongest features in the final model are filing-history and complexity features (`sig_rows` importance 0.3411, `rest_prev1` 0.2447) — whether the company restated last year and how messy its filings are — while the financial ratios contribute almost nothing." | sig_rows is the leaking feature, dropped in the cleaned model; the cleaned top feature is rest_prev1 at 0.4698. "The financial ratios contribute almost nothing" is wrong in the accuracy sense — dropping the 14 ratio features *improves* test accuracy to 0.8015, significantly (McNemar p = 1.3e-12, §14.3); they contribute ranking only. | "The strongest feature in the cleaned model is the filing-history feature `rest_prev1` (importance 0.4698) — whether the company restated last year — while the financial ratios contribute ranking only: dropping them improves test accuracy significantly, to 0.8015." |
| O-7 | §3 Gap | "A model that only looks at ratios misses the signal entirely." | "Entirely" is too strong: ratios-only XGBoost scores ROC-AUC 0.6953 — real ranking signal above chance — even though its accuracy (0.5676) is below the majority baseline (0.6229). The sentence is right about accuracy and wrong about signal. | "A model that only looks at ratios scores below the majority baseline on accuracy (0.5676 vs 0.6229), though it retains some ranking signal (ROC-AUC 0.6953)." |
| O-8 | §4 Innovation 1 | "First model on this dataset. No prior notebook exists on it, and the published restatement-prediction literature (logistic regression, LDA, decision trees, neural networks, Beneish-style scores) works on different datasets — AAER enforcement releases, 2001–2014, small samples, random splits. This is the first classifier trained and honestly evaluated on these filings." | "Random splits" false (O-4); "honestly evaluated" is false for the published evaluation: the headline was leaking and the winner was selected on the test set (M1). The "first" half stands with the O-4 qualifier. | "First model on this dataset (published August 2026). No prior notebook exists on it, and the published restatement-prediction literature works on different datasets — AAER enforcement releases, 2001–2014, small samples, mostly random splits. This is the first classifier trained on these filings, evaluated on a time split with the leak audited and the leaking features removed." |
| O-9 | §4 Innovation 2 | "Every feature is then rebuilt from earliest values, and the reconstruction counts are reported (68,237 revenue rows and 55,774 net-income rows differ from the annual table)." | "Every feature" is false: sig_rows / mean_competing / mean_distinct are same-period signal features, not earliest values, and the history features are final-status, not as-filed-at-the-time. Only the financial values were rebuilt from earliest values. | "Every financial value is then rebuilt from earliest values, and the reconstruction counts are reported (68,237 revenue rows and 55,774 net-income rows differ from the annual table); the same-period signal features could not be rebuilt point-in-time and were dropped instead." |
| O-10 | §4 Innovation 4 | "Train is period-ends up to 2020, validation 2021–2022, test 2023–2025 — no shuffling, so no future information leaks into training." | FALSE (Phase 4 §3.9): the leak was within-period, not across the split — the split is time-based, but the split alone does not make the features point-in-time. | "Train is period-ends up to 2020, validation 2021–2022, test 2023–2025 — no shuffling. The time split alone does not make the features point-in-time — see the leakage audit: the same-period signal features leaked within the period and were dropped, and the history features are post-dated (strict-PIT bound 0.6757)." |
| O-11 | §4 Innovation 4 | "The model is scored against the majority baseline (0.6229), and the threshold is swept on validation only (best 0.7 → val 0.8741) while the headline stays at the standard 0.5 threshold." | The val 0.8741 is the leaking number; the cleaned sweep gives val 0.8017 at 0.7 (test 0.8060). | "The model is scored against the majority baseline (0.6229) and the rest-prev1-only rule (0.7953), and the threshold is swept on validation only (best 0.7 → val 0.8017, test 0.8060) while the headline stays at the standard 0.5 threshold." |
| O-12 | §5 Methodology step 12 | "102 features, all from earliest values only: recomputed ratios, year-on-year growth, Beneish-style GMI / SGI / LVGI / TATA (DSRI, AQI, DEPI and SGAI are impossible — receivables, COGS, SG&A and depreciation are not in this dataset, stated in the notebook), restatement history (previous-year flag, count in prior 3 years), filing-complexity features (signal-row count, mean competing facts, mean distinct values, metrics reported, missingness), log size, SIC 2-digit and exchange." | "All from earliest values only" is false for the listed filing-complexity features (signal-row count, mean competing facts, mean distinct values are same-period signal features) and for the history features (final-status). 102 is the leaking feature count; the cleaned set is 99. | "99 features, financial values from earliest values only: recomputed ratios, year-on-year growth, Beneish-style GMI / SGI / LVGI / TATA (DSRI, AQI, DEPI and SGAI are impossible — receivables, COGS, SG&A and depreciation are not in this dataset), restatement history (previous-year flag, count in prior 3 years — final-status, post-dated in 69.81% of flagged rows), filing-complexity features (metrics reported, missingness), log size, SIC 2-digit and exchange. The three same-period signal features (signal-row count, mean competing facts, mean distinct values) were dropped because they leak the target." |
| O-13 | §6 Dataset table | "138,673 rows, 35.67% positive, 0 missing values in the key fields after imputation — 100% ready" | "100% ready" overstates: 96,710 rows have only 1 of the 24 financial columns present, and 84,571 rows (36.8%) were dropped with no characterisation of who was dropped (Phase 2 P2-3). True only for the key fields after imputation. | "138,673 rows, 35.67% positive, 0 missing values in the key fields after imputation — ready for modelling with median imputation, though 96,710 rows carry only 1 of 24 financial columns and 84,571 rows were dropped for missing all 10 core metrics." |
| O-14 | §7.1 Model comparison | "It beats the majority baseline by 0.2398 accuracy points, Logistic Regression by 0.0418 and RandomForest by 0.0419." | All three margins are the leaking ones. Cleaned XGBoost: +0.1692 over majority, +0.0194 over Logistic Regression, +0.0236 over RandomForest — and it is *below* the rest-prev1-only rule by 0.0032, the comparator this sentence omits. | "It beats the majority baseline by 0.1692 accuracy points, Logistic Regression by 0.0194 and RandomForest by 0.0236 — but it does not beat the rest-prev1-only rule, which scores 0.7953 against the model's 0.7921." |
| O-15 | §7.1 Model comparison | "XGBoost is selected on test accuracy and ROC-AUC, the two headline metrics." | Selection by test accuracy is the Phase 5+6 check-1 FAIL (M1): the test set was spent on selection and on reporting. "Selected on test accuracy" must be disclosed as the defect, not stated as the method. | "XGBoost has the highest test point estimate; selection was by test accuracy in this version (no validation-based selection — see §8), so the headline is reported with the winner's-curse bound of 0.0000 points and the CV ranking alongside it (LightGBM first, 0.8318 vs 0.8308)." |
| O-16 | §7.2 Confusion counts | "The model misses about 801 restated periods and over-flags about 2,054 clean ones — it leans towards flagging, which is the safer direction for a screening task, but the false-alarm rate is the cost." | Stale counts from the leaking model. Cleaned XGBoost: 2,103 misses, 2,219 false alarms — the lean is 2,219 vs 2,103, a 5.5% tilt, not a lean worth building a screening argument on — and "the safer direction for a screening task" is deployment framing for a use that has never been validated (§2.2 item 4). | "The model misses 2,103 restated periods and over-flags 2,219 clean ones — it leans only slightly towards flagging (2,219 vs 2,103). For a screening use, a miss is costlier than a false alarm in principle, but no screening deployment has been validated here, so no screening claim is made." |
| O-17 | §7.3 Feature importance | "The two filing-history features (`sig_rows`, `rest_prev1`) together carry 0.5858 of the importance: how many signal rows a filing generated and whether the company restated in the previous year are the strongest predictors." | The 0.5858 share is the leaking importance: sig_rows (0.3411) is the leak and must not appear in any importance claim. On cleaned features rest_prev1 alone carries 0.4698 and is the strongest predictor. | "The filing-history features carry the importance in the cleaned model: `rest_prev1` alone carries 0.4698 — whether the company restated in the previous year is the strongest predictor. The same-period signal feature `sig_rows` (0.3411 in the original model) was removed because it leaks the target." |
| O-18 | §7.3 Feature importance | "This is a genuine finding, reported as such: restatement risk lives in the reporting process, not in the reported numbers." | The "genuine finding" as written is built on the leaking feature (sig_rows 0.3411 of the 0.5858); the cleaned version — history dominates, ratios add ranking only — is a different, weaker finding, and the history half is post-dated (strict-PIT bound 0.6757). | "The cleaned finding is narrower: restatement risk lives in the reporting history, not in the reported numbers — the prior period's restatement dominates, the ratios add ranking but no accuracy, and the history itself is post-dated in 69.81% of flagged rows." |
| O-19 | §7.4 Threshold sweep | "The best validation threshold is 0.7 (val accuracy 0.8741, test accuracy 0.8665 vs 0.8627 at 0.5)." | Stale numbers from the leaking model. Cleaned: val 0.8017, test 0.8060 vs 0.7921 at 0.5. | "The best validation threshold is 0.7 (val accuracy 0.8017, test accuracy 0.8060 vs 0.7921 at 0.5)." |
| O-20 | §8 Validation | "Verdict: no overfitting. The model trains above its test score (0.8812 vs 0.8627), as expected, but the gap is small (0.0186) and the CV folds (0.9391–0.9577) agree with the test ROC-AUC (0.9438), so the model generalises to later filing years." | All numbers are the leaking version's. Cleaned XGBoost: train 0.7954 vs test 0.7921 (gap 0.0033), CV folds 0.8172–0.8426, test ROC-AUC 0.8500. The verdict direction survives; every number in it is the leaking model's. | "Verdict: no overfitting. The model trains above its test score (0.7954 vs 0.7921), as expected, but the gap is small (0.0033) and the CV folds (0.8172–0.8426) agree with the test ROC-AUC (0.8500), so the model generalises to later filing years on this split." |
| O-21 | §8 Validation | "Neither model is underfit: all four classifiers clear 0.82 test accuracy, and the gap between the best and worst classifier is only 0.0419." | False after correction: best is 0.7921, worst (RF) 0.7685, gap 0.0236 — no classifier clears 0.82. | "Neither GBDT is underfit by the project's own train–test-gap rule (gaps 0.0033 and 0.0184). No classifier clears 0.82 test accuracy (best 0.7921, worst 0.7685, gap 0.0236)." |
| O-22 | §8 Point-in-time caveat | "Together with `rest_prev1` (0.2447, the previous year's restatement flag — legitimate past information, but the single largest history feature), the filing-history features carry 0.5858 of the model's importance." | "Legitimate past information" is wrong: 69.81% of rest_prev1 = 1 flags were filed after the current period's original filing date (Phase 5+6 §6.4), and rest_prev1 is not "the single largest history feature" on the cleaned model at 0.2447 — it is 0.4698 and the largest feature overall. Credit: the caveat correctly flags sig_rows; this half is the part that is wrong. | "Together with `rest_prev1` (0.4698 on the cleaned model, the previous year's restatement flag — past information in name, but post-dated in 69.81% of flagged rows: the amendment that restated the previous period was filed after the current period's original filing date), the filing-history features carry the model's importance — which is why the headline is not a real-time forecast (strict-PIT bound 0.6757)." |
| O-23 | §8 Honest-ceiling discussion | "Test accuracy 0.8627 means the model gets about 6 in 7 company-years right and misses about 1 in 7." | Stale headline. Cleaned 0.7921 means about 4 in 5 right and about 1 in 5 missed. | "Test accuracy 0.7921 means the model gets about 4 in 5 company-years right and misses about 1 in 5." |
| O-24 | §8 Honest-ceiling discussion | "90% was not honestly reachable. No model in the comparison comes close to 0.90 on the test set (best 0.8627, second 0.8623), and the CV scores agree (best CV ROC-AUC 0.9476, which corresponds to the same accuracy band). Reaching 0.90 would need the restated values themselves as features — the leak this project removed." | Three faults: "90% was not honestly reachable" is unscoped (Phase 4 banned claim); the numbers are stale (cleaned: best 0.7921, second 0.7875, best CV 0.8318); and "the leak this project removed" is false — the project did NOT remove it: the final notebook trains *with* sig_rows (importance 0.3411). The audit removed it. | "90% was not honestly reachable with these as-filed features on this 2009–2025 sample. No model in the comparison comes close to 0.90 on the test set (best 0.7921, second 0.7875), and the CV scores agree (best CV ROC-AUC 0.8318). Reaching 0.90 would need the restated values themselves as features — the leak this audit removed." |
| O-25 | §9 Demo | "The demo is representative, not cherry-picked: 3 of 3 correct sits close to the full-test accuracy of 0.8627, and the near-boundary second call shows the model's uncertainty honestly." | 3/3 = 1.000 sits 13.7 points *above* 0.8627 (and 20.8 points above the cleaned 0.7921), not "close", and the Wilson 95% CI on 3/3 is [0.44, 1.00] — n = 3 cannot sit "close" to anything in a measurable sense. The second call's cleaned probability is 0.4803, not 0.4410. | "The demo is illustrative only, not cherry-picked: 3 of 3 correct (Wilson 95% CI 0.44–1.00) on the first three distinct test companies; the full-test accuracy is 0.7921, and the near-boundary second call (P = 0.4803) shows the model's uncertainty honestly." |
| O-26 | §9 Demo | "The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 7 company-years, and a first model on this dataset whose ceiling is set by what filings can reveal about reporting decisions, not by tuning." | Three faults: "misses about 1 in 7" is stale (cleaned: about 1 in 5); "first model on this dataset" needs the O-4 qualifier; "ceiling is set by what filings can reveal about reporting decisions, not by tuning" attributes the ceiling to an unmeasured cause — the ablations show no feature group closes the gap, but the ceiling's cause (auditor blindness vs capacity vs history length vs post-dated history) was never separated. | "The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 5 company-years, and a first model on this dataset (published August 2026) whose ceiling on these features and this sample is set by the information available at filing time, not by tuning." |
| O-27 | §10 Future Plan, item 3 | "Calibrate the probabilities. The model outputs probabilities (0.4410 on the near-boundary demo call); calibration curves and a decision threshold tuned per sector could cut the ~2,054 false alarms without losing the 0.8978 recall." | The 2,054 count and 0.8978 recall are the leaking model's false alarms and recall; cleaned: 2,219 false alarms, recall 0.7317, and the demo call is 0.4803. "Without losing recall" is unsubstantiated — any threshold move that cuts false alarms costs recall unless separation is perfect, and no per-sector threshold analysis exists. The proposal itself (calibration + per-sector thresholds) is sound. | "Calibrate the probabilities. The model outputs probabilities (0.4803 on the near-boundary demo call) and is miscalibrated by ~11 points (ECE 0.1087); calibration curves and a decision threshold tuned per sector could cut the 2,219 false alarms, at some cost to the 0.7317 recall — the trade-off to be measured, not assumed." |
| O-28 | §3 Gap | "Restatements are public, but which company will restate next is hard to predict." | "Will restate next" frames the task as forecasting future restatements; the model classifies a period whose restatement status is determined by later filings, and with post-dated history it is not a next-period forecast (§2.2 item 6). | "Restatements are public, but which company-year was restated is hard to recover from filing-time fields alone." |

**Count: 28 overreaching sentences quoted verbatim.** Of these, 12 carry
stale leaking numbers (O-2, O-3, O-11, O-14, O-16, O-19, O-20, O-21, O-23,
O-24, O-25, O-27 — O-3 and O-24 also carry the unscoped-90% claim), 6 are
the point-in-time cluster (O-1, O-5, O-9, O-10, O-12, O-22), 3 are the
importance-story cluster (O-6, O-17, O-18), 2 are the "first model"
qualifier (O-4, O-8), and the rest are the demo-representativeness sentence
(O-26, with O-25 in the stale-number group), "ratios miss entirely" (O-7),
"100% ready" (O-13), test-selection-as-method (O-15), and the forecast
framing (O-28). The abstract alone contains 4
(O-2, O-3, O-4, O-5). Every one needs rewriting in Phase 12/22 — O-2 in
particular cannot be fixed by deleting a word, because the report's
headline number itself is the leaking one, and O-10/O-12/O-22 cannot be
fixed by adding "strictly" alone, because the published importance and
counts behind them are the leaking version's.

README.md repeats (not double-counted — same claims, same corrections apply):
| README.md location | Sentence |
|---|---|
| Title line | "Predicting whether a US public company will materially restate a past annual filing — from the numbers as originally filed, never from the restated values. 138,673 company-years from 2009–2025, a strictly time-based split, and gradient boosting on 102 features." (O-1 + O-12: "never the restated values" is false for the model as built; 102 is the leaking feature count, cleaned 99.) |
| "Honest result" | "XGBoost test accuracy = 0.8627 (n = 20,787), ROC-AUC 0.9438, precision 0.7741, recall 0.8978, F1 0.8314." (O-2.) |
| "Honest result" | "No model honestly reaches 90% test accuracy on this target: restatements depend on reporting decisions and filing history that the numbers only partly reveal. The model beats the majority baseline (0.6229) by about 24 points and the per-country-style comparator is not applicable here — the honest comparator is the majority baseline and the per-model table below." (O-3, plus a second fault: the honest comparator is the rest-prev1-only rule at 0.7953, not the majority baseline.) |
| "Final prediction demo" | "Demo: **3 of 3 correct**. The second call is the honest one to notice: P = 0.4410 is close to the boundary, and it still landed on the right side." (O-25: cleaned P = 0.4803.) |
| "Figures" (feature-importance caption) | "Top 15 features by XGBoost gain — filing-history features dominate; financial ratios contribute little:" (O-6/O-17: the figure is the leaking importance table.) |
| "Figures" (PIT caveat) | "Point-in-time caveat: the top features (`sig_rows`, `mean_competing`, `mean_distinct`) are computed from the signals table for the same company-year being predicted, so they may partly encode the outcome — see the flagged caveat in REPORT.md section 8 before treating 0.8627 as a point-in-time forecast." (Correct as a caveat, but "may partly encode" understates a proven leak — P = 0.6101 vs 0.0000, 100% of positives — and it still cites the leaking 0.8627 as the number to be careful with.) |

## 18. Phase 9+10 issue list (new in this phase)

| # | Severity | Issue |
|---|---|---|
| D65-1 | Major | REPORT.md headlines the leaking 0.8627 / 0.9438 (§§2/7/8/9 + README); the cleaned headline (0.7921 / 0.8500) appears nowhere in REPORT.md or README.md. |
| D65-2 | Major | "No future information leaks into training" / "never the restated values" / "all from earliest values only" false as implemented (§§1/2/4/5; P2-1/M3) — the leak was within-period and the history is post-dated (69.81%). |
| D65-3 | Major | REPORT.md §7.3/§3 importance story is the leaking model's (sig_rows 0.3411 first, history 0.5858); cleaned top is rest_prev1 0.4698; sig_rows must not appear in any importance claim. |
| D65-4 | Major | The drop-ratios gain is significant (new in this phase): the 85-feature model beats the reported 99-feature model by +0.94 points accuracy (McNemar p = 1.3e-12, paired-bootstrap CI [+0.0068, +0.0119]) and +0.66 points F1 — the reported model is significantly worse than its own ablation; the "financials add value" story is inverted on accuracy. |
| D65-5 | Major | Per-group failures unreported: first-time restaters (recall 0.155, F1 0.216, model below the majority baseline); smallest-asset quartile (0.7250); OTC (0.7317); SIC2 67 (model 9.4 points below the rule). |
| D65-6 | Major | Calibration absent from the project; audit adds it (§13) — ECE 0.1087, worst in first-time rows (0.1341) and 2025 (0.1402); no probability may be quoted before recalibration + a reliability diagram. |
| D65-7 | Major | Selection is by test accuracy; there is no validation-based selection (M1 carried; quantified in §14 — CV-selection would crown LightGBM at 0.7875, a 0.46-point / 96-row difference; winner's curse 0.0000). |
| D65-8 | Minor | "90% was not honestly reachable" unscoped (§§2/8) — needs "with these as-filed features on this 2009–2025 sample" (Phase 4 banned claim). |
| D65-9 | Minor | "First model on this dataset" lacks the dataset-date qualifier (§§2/4/9); Kaggle Code-tab live-browser check still pending (Phase 4 open item 1). |
| D65-10 | Minor | "Random splits" blanket claim about the literature false (§§2/4; Bao 2020, Zavitsanos 2021, Filfilan 2026 evaluate forward in time). |
| D65-11 | Minor | Demo 3/3 presented as representative (§9); Wilson CI [0.44, 1.00]; cleaned probabilities 0.0555/0.4803/0.7020. |
| D65-12 | Minor | "100% ready" (§6) overstates — 96,710 rows have only 1 of 24 financial columns present; 84,571 dropped rows uncharacterised (P2-3). |
| D65-13 | Minor | Modelled set is 15,006 CIKs, never stated; "16,918 registrants" elides raw vs modelled (P2-3 carried). |
| D65-14 | Minor | §7.2 "safer direction for a screening task" is deployment framing without any deployment validation. |
| D65-15 | Minor | 65-A report §31/§95 states selection on validation accuracy while the code selects on test accuracy (M1 carried; text/code mismatch). |
| D65-16 | Minor | §7.4 threshold-sweep numbers are the leaking model's (val 0.8741, test 0.8665); cleaned sweep (val 0.8017, test 0.8060 at 0.7) appears nowhere in REPORT.md. |
| D65-17 | Info | No fraud/misstatement/returns/profit/investment-advice wording found in REPORT.md or README.md (positive finding, §2.2) — add an explicit not-investment-advice and not-a-deployment disclaimer anyway, because "restatement risk" and "screening task" language invite misreading. |
| D65-18 | Info | REPORT.md §8's PIT caveat is a genuine strength (it flags the sig_rows risk before the audit) — but its rest_prev1 half ("legitimate past information") is wrong and its "required next step" (the PIT audit) has now been done. Update the caveat, do not delete it. |
| D65-19 | Info | Drop-growth gain is also significant on accuracy (p = 0.0034) but not on F1; both ablation gains are single-seed. A repeated-seed (3–5 seeds) ablation on the selection set is owed before any feature is dropped. |
| D65-20 | Info | Per-year CIs new in this phase: 2025 [0.807, 0.826] vs 2023 [0.772, 0.791] do not overlap (m5 carried, quantified). The pooled headline is not representative of any single year; per-year reporting is mandatory. |

**Counts: Critical 0, Major 7 (D65-1–D65-7), Minor 9 (D65-8–D65-16), Info 4 (D65-17–D65-20). Total 20.**

---
*Phases 9+10 complete. Every new number above traces to `phase9_10_results.json`
(script `phase9_10_analysis.py`, log `phase9_10_analysis.log`), to
`phase9_10_dropratios_results.json` (script `phase9_10_dropratios.py`, log
`phase9_10_dropratios.log`), or to the cited phase record; the XGBoost
confusion matrix in §3.1 was verified against Phase 5+6 §6.3 (assert passed
in the script), the LR/RF/LGBM matrices likewise against the Phase 5+6
refit, the Brier/ECE values against Phase 5+6 §6.3, and the ablation point
estimates against Phase 5+6 §5.6; test-side covariates (pyear,
rest_prev1, rest_count_prev3, exchange, log_assets, n_missing_fin, sic2)
were joined from `phase5_6_test_frame.csv` with alignment 1.0000 against
the stored `y_test`. No notebook was re-executed; no model was refit except
the two ablation refits for the §14.3 significance test; no original file
was modified. One correction to the audit's own record: Phase 5+6 issue m7
recorded the drop-ratios gain as "not significance-tested here and not
claimed as an improvement" — it is now tested and it IS significant
(McNemar p = 1.3e-12), which upgrades m7 into D65-4.*
