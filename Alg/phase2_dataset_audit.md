# Phase 2 — Dataset Authenticity & Quality Audit — Project 65: SEC Fundamentals — Predicting SEC Restatements from Fundamentals

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026, ~11:40–12:00 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Project folder:** `~/workspace/kaggle-original/65-sec-fundamentals/`
- **Dataset:** Kaggle `darkmatternet/sec-company-fundamentals-ratios-restatements` ("SEC Company Fundamentals, Ratios & Restatements")
- **Method:** independent recomputation from disk with `working/65/phase2_audit.py`
  (stdlib + pandas + NumPy + scikit-learn, 13.4 s; no download — the 223 MB dataset was
  already on disk) plus a follow-up quantification script (`phase2_followup_log.txt`).
  Full numeric output: `working/65/phase2_audit_results.json`. Licence checked from the
  live Kaggle dataset page text (fetched 8 Dec 2026) and from every on-disk file.
- **Verdict: FAIL — CRITICAL LEAK (P2-1).** Every headline dataset count reproduces exactly
  from disk (§1), the cleaning replay is exact (§4), the split replays exactly (§5), and
  the source manifest's SHA-256 hashes match for every file present (§2). But the dataset
  construction itself leaks the target: **P(restated=1 | sig_rows > 0) = 0.6101 vs
  P(restated=1 | sig_rows = 0) = 0.0000 — every one of the 49,471 positive rows has at least
  one signal row, and no row without a signal row is ever positive** (§7). The 65-A Step 0
  leak proof reproduces **exactly** on every number (§7). The leaking headline
  (XGBoost test 0.8627 / ROC-AUC 0.9438) is therefore not a forecast; the honest headline
  is the cleaned 0.7921 / 0.8500 (65-A, reproduced exactly by this audit's Phase 3
  corrected notebook). Two further Major findings: the target and the leaking features are
  built from the *same* signal rows, so the leak is structural, not incidental (P2-4);
  and the all-10-core-metrics-missing drop silently removes 84,571 rows (36.8% of the
  annual table) with no characterisation of who is dropped (P2-3).

## 1. Reproduction summary — every published count verified exactly

| Claim (REPORT.md / notebook stored outputs) | Independent recomputation | Match |
|---|---|---|
| Annual table 230,187 rows × 34 cols | Same from disk; column list identical | ✅ exact |
| Signals table 934,309 rows × 19 cols | Same | ✅ exact |
| Reference table 16,918 rows × 6 cols | Same | ✅ exact |
| Data dictionary 32 rows | Same | ✅ exact |
| 16,918 registrants; annual covers 15,955 distinct CIKs | Same (15,955) | ✅ exact |
| Annual period-end years 2009–2026 | Same; 2026 = 4,886 rows | ✅ exact |
| Target sensitivity: ≥1% → 0.2317; ≥5% → 0.1796; ≥1% + size → 0.2074; NI/revenue → 0.1506; amended → 0.0280 | Same shares and positive counts (53,325 / 41,351 / 47,732 / 34,658 / 6,451) | ✅ exact |
| m1s rate by year (2009 0.0848, 2011 0.3170, 2020 0.1774, 2024 0.2219, 2026 0.0387 censored) | Same in every year (18 rows) | ✅ exact |
| Latest value = annual revenue in 79.48% of matched rows; earliest in 20.13% | 0.7948 / 0.2013 on 30,804 matched rows | ✅ exact |
| Modelled rows 138,673; positives 49,471; rate 0.3567 | Same | ✅ exact |
| Split train 100,868 / val 17,018 / test 20,787 | Same; positive rates 0.3625 / 0.2979 / 0.3771 | ✅ exact |
| Signals: quarterly 624,400 / annual 309,909; 16 metrics | Same | ✅ exact |
| Signals: 38.84% pct-change exactly 0; 42.62% ≥1%; 31.00% ≥5%; amended True 324,381 / False 609,928; distinct values = 2 in 627,610 rows; competing_fact mean 3.54, max 31 | Same in every figure | ✅ exact |
| Quality report passed, 5,845,322 rows, 26 cols, generated 2026-08-16T18:49:42Z | Same (but see P2-5: it checks a table not on disk) | ✅ exact |
| `results_summary.csv` 9 rows; XGB test 0.8627 / ROC-AUC 0.9438 / F1 0.8314 | Same file (md5 `a0ea50e9…`); values match notebook stored outputs | ✅ exact |

## 2. Source, organisation, and provenance

- **Source:** Kaggle dataset `darkmatternet/sec-company-fundamentals-ratios-restatements`.
  The Kaggle dataset page (fetched 8 Dec 2026) confirms the slug, the title, the
  "16,918 U.S. public registrants covering fiscal periods ending from 2009 through …"
  description, the SEC EDGAR source ("Source: SEC EDGAR APIs and bulk archives"), and
  the 10-file / 546.11 MB full download. The on-disk `source_manifest.json` carries the
  same `dataset_id`, `generated_at_utc` 2026-08-16T18:42:25Z, the SEC bulk-archive URLs
  (`companyfacts.zip`, `submissions.zip`) with SHA-256 hashes, and per-file SHA-256 hashes.
- **SHA-256 verification against the manifest:** all 6 hashed files present on disk match
  exactly (`canonical_metric_mapping.csv`, `company_fundamentals_annual.csv`,
  `company_reference.csv`, `data_dictionary.csv`, `quality_report.json`,
  `restatement_and_amendment_signals.csv`). No present file is corrupt or silently altered.
- **Local copy is a 7-of-10-file subset (P2-5):** the manifest lists 10 output files; absent
  locally are `company_fundamentals_quarterly.csv`, `company_fundamentals_ttm.csv`,
  `financial_facts_long.parquet`, `dataset-cover-image.png`, and `dataset-metadata.json`.
  The notebook uses only the annual + signals + reference + dictionary + quality-report
  files, so nothing it does needs the missing files — but the quality report's 5,845,322
  checked rows are the `financial_facts_long` table (5,845,322 selected facts per the
  manifest), which is **not on disk**: the "quality report passed" claim cannot be
  re-checked from the local files, only quoted.
- **No per-row provenance beyond the files:** each signal row carries `accession_number`,
  `form`, `filed_date`/`earliest_filed_date`/`latest_filed_date`, and the XBRL source tag;
  each annual row carries its period dates and fiscal fields. No sampling was applied; the
  notebook uses the full annual table as downloaded.

## 3. Class distribution and imbalance

| Set | Rows | Positives | Positive rate |
|---|---|---|---|
| Modelled (all) | 138,673 | 49,471 | 0.3567 |
| Train (period-end ≤ 2020) | 100,868 | 36,562 | 0.3625 |
| Val (2021–2022) | 17,018 | 5,070 | 0.2979 |
| Test (2023–2025) | 20,787 | 7,839 | 0.3771 |

- The task is imbalanced but not severely (36/64 overall); the dummy-majority baseline is
  0.6229 on test, which is why accuracy alone flatters every model. The val positive rate
  (0.2979) is notably lower than train/test — the threshold sweep is tuned on val (best 0.7),
  so the val/test rate gap matters for threshold transfer (Phase 6 item).
- Per-company restatement counts (notebook cell 19, reproduced in the stored outputs):
  most companies restate rarely; the history features (`rest_prev1`, `rest_count_prev3`)
  exploit the strong autocorrelation (P(restated | rest_prev1=1) = 0.7093 vs 0.1922 given 0;
  univariate ROC-AUC of `rest_prev1` alone 0.7444 — legitimate past information, see §7).

## 4. Cleaning replay — 230,187 → 138,673 replays exactly

| Step (notebook cells 22–23) | Removed | Remaining | Verified |
|---|---|---|---|
| Raw annual rows | — | 230,187 | ✅ exact |
| Drop placeholder CIK `0000000000` (16 rows), non-FY/missing `fiscal_period` (2,055), period-end year 2026 (4,886) | 6,943 (14 rows overlap two rules) | 223,244 | ✅ exact |
| Drop rows with all 10 core metrics missing | 84,571 | 138,673 | ✅ exact |

- The second drop is the big one (P2-3): **84,571 rows — 36.8% of the annual table, 37.9%
  of the FY≤2025 set — are removed for having all 10 core metrics missing**, and neither
  REPORT nor the notebook characterises them (which years, which companies, whether they
  are small/early filers). The modelled set is 15,006 distinct CIKs, down from 15,955 in
  the annual table and 16,918 in the reference table. Any claim about "16,918 registrants"
  is true of the raw dataset only, not of the modelled set.
- Other annual-table facts (reproduced): 0 duplicate (cik, period_end) rows; fiscal_period
  FY 228,132 / Q3 559 / Q4 547 / Q2 371 / Q1 346 / missing 220 / CY 9 / T3 3; only 393 rows
  have all 24 financial columns present; 0 rows have none of the 24 present; missingness is
  extreme in the raw table (debt_to_equity missing 188,933; total_debt 187,124; revenue
  140,540) — the median-imputation + winsorisation in `prep()` is doing heavy work, and
  `n_missing_fin` (a top-5 cleaned-model feature) partly measures "how much of this filing
  exists at all".

## 5. Time split — 100,868 / 17,018 / 20,787 replays exactly, no straddle

- Split rule (cell 25): train = `period_end` year ≤ 2020; val = 2021–2022; test = ≥ 2023.
  Replayed exactly, including positive rates. Train years 2009–2020, val 2021–2022, test
  2023–2025. **No year straddles the split.**
- The split is by *period-end year*, not by filing date: a test row's period ends in
  2023–2025, but its restatement signals may be filed much later (median latest−earliest
  filing gap is 365 days; 99.94% of signal rows have `latest_filed_date` after the period
  end). The split therefore does **not** by itself make the features point-in-time — that
  is exactly the gap the leak exploits (§7). The split is clean across time in the
  period-end sense; the leakage is within-period, not across the split (the leak is present
  in train, val and test alike — see §7 leak-by-split).

## 6. Licence and permitted use — NOT STATED ANYWHERE (P2-6)

- **Kaggle dataset page (fetched 8 Dec 2026):** the "License" metadata section is **empty**
  — no licence is stated on the page.
- **On disk:** no licence statement in README.md, REPORT.md, `source_manifest.json`,
  `data_dictionary.csv`, or `quality_report.json`, and no licence file in the repo.
- **65-A's report asserts** the dataset is "U.S. Government Works" — but cites no licence
  statement for it. The underlying source (SEC EDGAR) is U.S. federal government data, which
  makes that assertion plausible, but it is **not verified from any licence statement**: the
  Kaggle dataset as published is a derived, curated product (canonical metric mapping,
  selection, signal derivation) whose licence is unstated. Research use of the local copy is
  low-risk in practice (the dataset is not redistributed — no `data/` in the repo), but the
  licence must be recorded as **unknown / unstated**, not as "U.S. Government Works", until
  a licence statement is found. **Open item for Phase 12/22:** state "licence not stated on
  the Kaggle dataset page or in any project file" and do not repeat the 65-A assertion
  without a source.

## 7. Point-in-time structure and the leak — the central finding (P2-1, P2-4)

### 7.1 Which columns are known when

| Information | Known at original filing time? | Evidence |
|---|---|---|
| Annual-table financials (`revenue`, `assets`, …) | **No — latest restated values.** Latest signal value equals the annual-table revenue in 79.48% of matched rows (earliest in 20.13%), on 30,804 matched rows. | §1; notebook cell 16 |
| Earliest as-filed values (`*_orig`, from `earliest_value`) | Yes — reconstructed from the signals table; the legitimate fix for the annual-table leak, and the notebook does it. | Cells 23–24 |
| Growth / Beneish features (`gr_*`, `beneish_*`, ratios `*_o`) | Yes — built from `*_orig` values only. | Cell 24 |
| `rest_prev1` / `rest_count_prev3` | Yes — prior modelled years' targets, shifted within company (median gap to previous modelled row 365 days; only 0.25% of rows have a previous modelled row > 400 days earlier). | Cell 24; follow-up |
| `n_metrics_reported` (count of core metrics present in the annual table) | Presence-based; PIT rebuild (65-A definition) shows **0 of 138,673 rows differ** — no leak via this feature. | Follow-up; 65-A Step 0 |
| `n_missing_fin` | Presence-based over 24 annual-table columns; **not PIT-tested** (open item — presence patterns could in principle reflect later filings, though the `n_metrics_reported` PIT result suggests presence is stable). | — |
| `sig_rows` / `mean_competing` / `mean_distinct` | **No — counted over ALL deduped annual signal rows for the same (cik, period_end), regardless of filing date.** | Cell 24; below |
| Target `restated` | Derived from the **same** signal rows (material = \|pct\| ≥ 1% and \|chg\| ≥ 0.1% of scale, over the 10 core metrics, after dedup by `latest_filed_date` keep-last). | Cell 23 |

### 7.2 The leak proof — 65-A Step 0 reproduces EXACTLY

Independently recomputed from disk (own implementation of the notebook's cell 22–24
definitions; 65-A's `audit_step0.py` was read only to confirm the definitions, not copied):

| Measure | 65-A Step 0 | This audit (Phase 2) | Match |
|---|---|---|---|
| Modelled rows / positives / rate | 138,673 / 49,471 / 0.3567 | 138,673 / 49,471 / 0.3567 | ✅ exact |
| P(restated=1 \| sig_rows > 0) | 0.6101 (n=81,092) | 0.6101 (n=81,092) | ✅ exact |
| P(restated=1 \| sig_rows = 0) | 0.0000 (n=57,581) | 0.0000 (n=57,581) | ✅ exact |
| Positives with sig_rows = 0 | 0 (implied) | 0 — 100% of positives have sig_rows > 0 | ✅ exact |
| Univariate ROC-AUC, sig_rows | 0.8672 | 0.8672 | ✅ exact |
| Univariate ROC-AUC, mean_competing | 0.8208 | 0.8208 | ✅ exact |
| Univariate ROC-AUC, mean_distinct | 0.8728 | 0.8728 | ✅ exact |
| Prescribed PIT filter keep share | 0.9813 | 0.9813 | ✅ exact |
| Periods where PIT sig_rows differs | 2,889 | 2,889 | ✅ exact |
| Mean \|sig_rows − sig_rows_pit\| | 0.0414 | 0.0414 | ✅ exact |
| n_metrics_reported PIT rows changed | 0 | 0 | ✅ exact |
| Split sizes train/val/test | 100,868 / 17,018 / 20,787 | 100,868 / 17,018 / 20,787 | ✅ exact |

Leak by split (this audit): train P(restated | sig>0) = 0.6293, P(| sig=0) = 0.0000
(univariate AUC 0.8746); val 0.4955 / 0.0000 (0.8474); test 0.6142 / 0.0000 (0.8499).
The leak is present in every split — it is a property of the feature construction, not
of the split.

### 7.3 Why the leak is structural (P2-4), not a coding slip

- The target is defined as "at least one core-metric signal row is material". `sig_rows`
  counts signal rows for the same (cik, period_end). A signal row exists precisely where a
  value was reported more than once or amended — i.e. where the restatement process
  happened. So `sig_rows > 0` is **necessary** for `restated = 1` (100% of positives have
  it) and `sig_rows = 0` is **sufficient** for `restated = 0` (0 of 57,581 such rows is
  positive). The feature and the target are two views of the same signal rows.
- The single-feature rule "predict restated iff sig_rows > 0" already scores **0.772
  accuracy** on the modelled set (vs 0.6433 dummy-majority) — before any model is trained.
  The full XGBoost headline of 0.8627 is only 9 points above that one-feature rule.
- The PIT test sharpens the point: only 5,789 of 309,909 deduped annual signal rows
  (1.87%) were filed *after* the period's original filing date (min `earliest_filed_date`),
  and the PIT filter changes `sig_rows` for only 2,889 of 138,673 periods (2.1%). The leak
  is therefore **not** mainly about late-filed rows: it is that the *existence* of a signal
  row for a period — even one filed at the original filing date — already encodes that the
  value was re-reported/amended, which is the outcome being predicted. Dropping the three
  features (the 65-A correction, reproduced in Phase 3) is the honest fix; a PIT rebuild of
  the same features would keep almost all of the leak (only 2.1% of periods change).
- Timing context: 99.76% of signal rows have `earliest_filed_date` after the period end and
  85.6% (800,248/934,309) have `latest_filed_date` strictly after `earliest_filed_date`
  (median gap 365 days). A signal row is, by construction, a *later* observation about a
  period — counting it as a feature for that period is counting the future.

### 7.4 A measurement caveat on the univariate AUCs (P2-2)

The 0.8208 / 0.8728 univariate AUCs for `mean_competing` / `mean_distinct` are artefacts
of the NaN encoding, and 65-A's Step 0 reports them without this note:

- `mean_competing` and `mean_distinct` are NaN for all 57,581 sig_rows=0 rows (all negative),
  and the audit fills NaN with 0 before scoring. Among sig_rows > 0 rows only, the AUCs
  collapse: **mean_competing 0.4944** (no signal at all — its group means are 3.72 vs 3.62,
  essentially identical) and **mean_distinct 0.6411** (vs 0.8728 with the fill). Even filling
  with the median instead of 0 gives 0.4976 / 0.5781. The honest statement is: `sig_rows`
  itself is the leaky feature (AUC 0.8672 overall, 0.6253 among sig>0 rows); `mean_competing`
  carries no additional signal beyond "a signal row exists", and `mean_distinct` carries
  only a weak one. The notebook's feature-importance story (mean_distinct 0.0740,
  mean_competing 0.0622, ranked 3rd/4th) is likewise mostly the "signal row exists" effect
  plus the median-imputation of NaN (see Phase 3, C-01): in `prep()`, the 57,581 NaN rows
  are filled with the *train median* of each feature — a value computed from signal rows —
  so a no-signal row is imputed as if it had a typical signal row's competing/distinct
  counts.
- Joint view: P(restated | sig>0 and rest_prev1=1) = 0.8317 vs P(restated | sig>0 and
  rest_prev1=0) = 0.4181. The two strongest features interact: the leak tells the model a
  restatement process happened, and the history tells it the company is a repeat restater.

## 8. Other quality observations

- **No unreadable/missing dataset file (for the files the notebook uses):** all 7 local
  files read cleanly; the two CSVs parse with no dtype warnings in the audit run.
- **Outliers:** financial magnitudes are extreme but real (revenue describe: median far below
  the 99th percentile; see `phase2_audit_results.json`); the notebook's winsorisation to
  train 1st/99th percentiles tames them. No evidence of systematic corruption: the
  latest-vs-earliest revenue check (79.48%) is consistent with a snapshot of latest values,
  not with corrupted data.
- **Signal-row dedup is a no-op (P2-7):** cell 23 sorts annual signal rows by
  `latest_filed_date` and drops duplicates on (cik, period_end, metric) keep-last — but
  there are **0 duplicate keys** (309,909 rows before and after). The sort-by-latest-filing
  choice therefore has no effect on the data, but it is a post-restatement ordering baked
  into the pipeline's logic; harmless here, worth noting because a reader assumes a dedup
  happened.
- **2026 right-censoring is real and disclosed:** the 2026 m1s rate is 0.0387 (vs ~0.20 in
  2023–2025) because recent periods have not had time to be restated; excluding 2026
  (4,886 rows) is correct.
- **Reference vs annual coverage:** 963 of the 16,918 reference registrants have no annual
  rows at all; the modelled set covers 15,006 CIKs.
- **Figure/CSV staging:** `results_summary.csv` is byte-identical at top level and in
  `github/` (606 B, md5 `a0ea50e9…`); the two staged figures are the notebook's stored
  inline PNG outputs (verified byte-identical in Phase 3).

## 9. Findings register (Phase 2)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| P2-1 | **Critical** | Point-in-time leak: P(restated=1 \| sig_rows>0) = 0.6101 vs 0.0000 given sig_rows=0; 100% of positives have sig_rows>0; single-feature rule already 0.772 accuracy. The 0.8627/0.9438 headline is not a forecast. 65-A Step 0 reproduces exactly on every number. | §7.2; `phase2_audit_results.json` |
| P2-2 | **Major** | Univariate AUCs for mean_competing (0.8208) / mean_distinct (0.8728) are NaN→0 artefacts: among sig>0 rows only they are 0.4944 / 0.6411. mean_competing carries no signal beyond "a signal row exists". 65-A Step 0 reports the inflated values without this note. | §7.4; `phase2_followup_log.txt` |
| P2-3 | **Major** | All-10-core-missing drop removes 84,571 rows (36.8% of the annual table) with no characterisation of who is dropped; modelled set is 15,006 CIKs, not 16,918 registrants. | §4 |
| P2-4 | **Major** | Target and leaking features are built from the same signal rows — the leak is structural: sig_rows>0 is necessary for restated=1. A PIT rebuild would change sig_rows for only 2.1% of periods, so PIT-rebuilding the features would keep almost all of the leak; dropping them is the fix. | §7.3 |
| P2-5 | **Minor** | Local dataset is a 7-of-10-file subset of the Kaggle release (missing quarterly, TTM, `financial_facts_long.parquet`); the quality report's 5,845,322 checked rows are the missing parquet table, so "quality report passed" cannot be re-checked locally. Manifest SHA-256 matches for all 6 present hashed files. | §2 |
| P2-6 | **Minor** | Licence not stated anywhere: Kaggle page Licence section empty (fetched 8 Dec 2026); no licence in README/REPORT/manifest/data files. 65-A's "U.S. Government Works" is an unattributed assertion — record licence as unknown. | §6 |
| P2-7 | **Minor** | Cell-23 signal dedup (sort by `latest_filed_date`, keep-last) is a no-op: 0 duplicate (cik, period_end, metric) keys, 309,909 rows before and after. | §8 |
| P2-8 | **Info** | All headline dataset counts reproduced exactly (see §1 table): shapes, target sensitivity, year rates, 79.48% latest-value match, cleaning 230,187 → 138,673, split 100,868/17,018/20,787. No fabrication or arithmetic error in the dataset counts. | §1, §4, §5 |
| P2-9 | **Info** | `rest_prev1` is legitimate past information (P=0.7093 given 1 vs 0.1922 given 0; AUC 0.7444) and survives as the top cleaned-model feature (importance 0.4698). Not leakage. | §3, §7.1 |
| P2-10 | **Info** | `n_metrics_reported` is PIT-clean: rebuilding it from as-filed presence changes 0 of 138,673 rows. `n_missing_fin` was not PIT-tested — open item for Phase 6. | §7.1 |
| P2-11 | **Info** | 2026 right-censoring confirmed (m1s rate 0.0387); excluding 2026 is correct. 963 reference registrants have no annual rows. | §8 |

## 10. Open items for later phases

1. Use the cleaned headline (0.7921 / 0.8500) as the project's honest result everywhere;
   never quote 0.8627/0.9438 without the leak audit (Phase 3 corrected notebook does this;
   Phase 12/22 must rewrite REPORT §7/§8 and the README accordingly).
2. Correct the 65-A Step 0 univariate-AUC reporting for mean_competing/mean_distinct with
   the NaN→0 artefact note (P2-2) — the 65-A journal report inherits those numbers.
3. Characterise the 84,571 all-core-missing dropped rows (years, CIKs, size) and state the
   modelled-set coverage (15,006 CIKs) wherever "16,918 registrants" is claimed (Phase 12/22).
4. Resolve the licence: record "not stated" (P2-6); do not repeat "U.S. Government Works"
   without a licence source.
5. PIT-test `n_missing_fin` (presence-based, untested) in Phase 6; consider whether the
   median-imputation of NaN mean_competing/mean_distinct matters once the features are
   dropped (it does not — they are gone in the corrected notebook).
6. Phase 5/6: the cleaned model's edge over the sig_rows>0 rule (0.7921 vs 0.772) and over
   the dummy baseline (0.6229) is the honest effect size to explain; the val positive-rate
   dip (0.2979) and threshold transfer (val 0.7 → test 0.8060 cleaned) need CIs.

---
*Phase 2 complete. All numbers above are recomputed from disk in this audit
(`phase2_audit.py`, `phase2_audit_results.json`, `phase2_followup_log.txt`); stored
CSVs were used only as comparison targets, never as the source of a claimed number.
The 65-A Step 0 leak proof reproduces exactly on every reported number.*
