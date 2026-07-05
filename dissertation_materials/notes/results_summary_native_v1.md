# Results Summary - Native V1 (Phases 0-3 Consolidated)

This note consolidates the four analysis blocks completed after the native_v1 rebuild:
Phase 0 reporting fixes, Phase 1 outlier-cap sensitivity, Phase 2 BER-vs-CO2
disagreement analysis, and Phase 3 technical priority score. Every number below is
produced by a named script and stored in a named table; nothing is quoted from memory.

Producing scripts:

- Phase 0: `src/20_phase0_reporting_fixes_native_v1.py`
- Phase 1: `src/21_outlier_sensitivity_native_v1.py`
- Phase 2: `src/22_ber_co2_disagreement_native_v1.py`
- Phase 3: `src/23_priority_score_native_v1.py`

Upstream pipeline (unchanged by these phases): cleaning
`src/14_create_clean_dataset_from_native_v1.py`, EDA `src/16_rerun_eda_native_v1.py`,
Model A `src/17_rerun_model_a_native_v1.py`, twin check
`src/19_duplicate_feature_twin_leakage_check_native_v1.py`.

## 1. Foundation (fixed inputs all phases verified against)

- Cleaned native_v1 dataset: 1,151,242 rows, `data/processed/ber_clean_existing_native_v1.parquet`.
- Modelling view: 1,151,173 rows after excluding 69 `construction_age < 0` records;
  temporal split train 855,030 / validation 108,362 / test 123,994 / 2026 holdout 63,787
  (`outputs/tables/model_a_split_counts_native_v1.csv`).
- Training-set thresholds (never recomputed; `outputs/tables/model_a_train_thresholds_native_v1.csv`):
  BER top-10 402.57, BER top-20 313.44, CO2 top-10 97.85, CO2 top-20 73.16.
- Seed 42 throughout. Raw and canonical files untouched; all new outputs versioned `_native_v1`.

## 2. Phase 0 - Reporting Fixes (script 20)

### 2.1 Recovered-rows year distribution (0.1)

Table: `outputs/tables/recovered_rows_year_distribution_native_v1.csv`.

The native canonical (1,411,418 rows) recovers 362,843 rows lost to the Excel row limit
(1,048,575). The truncation was NOT a clean chronological cut: assessment years up to
2012 were nearly complete in the xlsx (< 2.3% missing per year), while every year from
2013 onwards lost roughly 22-40% of its native rows - the largest relative losses in
2013-2017 (34-40%) and the largest absolute losses in the high-volume recent years
(2025 alone: +35,566 rows). 99.1% of recovered rows fall in 2013+, exactly the period
the temporal split relies on.

### 2.2 Prevalence-aware 2026 scale-change comparison (0.2)

Tables: `outputs/tables/holdout_2026_prevalence_aware_metrics_native_v1.csv`,
`outputs/tables/holdout_2026_rating_distributions_pre_post_native_v1.csv`.
Recomputed values were cross-checked exactly against
`outputs/tables/model_a_2026_pre_post_scale_change_metrics_native_v1.csv`.

For the headline CO2 top-10 PR-AUC drop (0.5586 pre vs 0.2226 post 24 May 2026):
realised prevalence fell 0.0483 -> 0.0325 (-33% relative), the prevalence-normalised
view (PR-AUC / prevalence) fell 11.56 -> 6.84 (-41%), and ROC-AUC fell 0.9415 -> 0.8992.
Conclusion: the drop is BOTH a mechanical prevalence effect AND genuine ranking
degradation; neither alone explains it. BER top-20 is essentially unaffected
(ROC-AUC 0.9019 -> 0.9015; recall@20 actually rises 0.6999 -> 0.7313). The post-change
subgroup is small (6,821 rows), so its metrics are indicative only.

The numeric rating fields DID shift after the scale change, not just the displayed
band: co2rating mean 42.50 -> 36.68 (KS statistic 0.1093, p ~ 8e-64) and berrating mean
194.60 -> 183.40 (KS 0.0544, p ~ 4e-16). Post-change records were quarantined in the
sensitivity holdout and never used for training.

### 2.3 Feature-twin check re-emission (0.3)

Tables: `outputs/tables/feature_twin_recheck_metrics_native_v1.csv` (includes signed
`without_twin_minus_all_rows` difference rows), `outputs/tables/feature_twin_recheck_twin_rates_native_v1.csv`.

Signature A test twin rate verified at 76.71%. Signed differences (no-twin minus
all-test, Signature A, test split, recall@20 headline): BER top-20 +0.0088, CO2 top-20
-0.0093 - both small. The no-twin cohort has materially higher realised prevalence
(e.g. 0.1440 vs 0.1170 for CO2 top-20), which inflates raw PR-AUC gaps between cohorts;
prevalence is now reported alongside every figure. Framing: the 76.71% twin rate is a
property of a deliberately coarse six-feature space over 855,030 training rows, not
evidence of dwelling-level leakage (no address/MPRN exists in the public data).

### 2.4 LogisticRegression encoding audit (0.4)

Table: `outputs/tables/lr_encoding_audit_native_v1.csv`.

All four saved LogisticRegression pipelines use OneHotEncoder for categoricals
(verified by loading the joblib artefacts); HGB models use OrdinalEncoder, appropriate
for trees. LogisticRegression CAN therefore be described as a fair linear benchmark.
No retraining was needed.

## 3. Phase 1 - Outlier-Cap Sensitivity (script 21)

Tables: `outputs/tables/outlier_sensitivity_variant_summary_native_v1.csv`,
`outputs/tables/outlier_sensitivity_metrics_native_v1.csv`,
`outputs/tables/outlier_sensitivity_rank_stability_native_v1.csv`.
Note: `reports/notes/outlier_sensitivity_native_v1_notes.md`.

Three cleaning variants from the canonical, changing ONLY the target caps: tight
(BER 1000 / CO2 300; 1,146,030 rows), current (1500 / 500; 1,151,242 rows), loose
(uncapped; 1,152,325 rows). The replayed current variant reproduced the existing
cleaned file exactly (row count, cleaning-log cap removals 1,083 BER / 1 CO2, value
order, split sizes, all four persisted thresholds) before any variant was used. The
current model was NOT retrained; tight/loose retrained the identical HGB specification
(all four targets) on their own splits and thresholds.

- Train top-20 thresholds barely move: BER 310.72 / 313.44 / 313.95; CO2 72.57 / 73.16 / 73.29.
- Test recall@20 (tight / current / loose): BER top-20 0.6685 / 0.6783 / 0.6815;
  CO2 top-20 0.7453 / 0.7485 / 0.7507 (max spread 0.013).
- Rank stability on the 123,595 common test rows: Spearman >= 0.9967 across all pairs
  and targets (>= 0.9988 for top-20 targets); top-20% selection Jaccard 0.951-0.976.

VERDICT: the screening conclusions are ROBUST to the outlier-cap choice.

## 4. Phase 2 - BER-vs-CO2 Disagreement (script 22)

Tables: `outputs/tables/ber_co2_disagreement_cells_native_v1.csv`,
`outputs/tables/ber_co2_threshold_regimes_native_v1.csv`,
`outputs/tables/ber_co2_disagreement_profile_high_ber_only_native_v1.csv`,
`outputs/tables/ber_co2_disagreement_profile_high_co2_only_native_v1.csv`.
Note: `reports/notes/ber_co2_disagreement_native_v1_notes.md`.

Regime distinction (stated explicitly): this analysis uses FULL-DATASET top-20%
percentile ranks (descriptive / priority-score regime: BER 299.40, CO2 69.47 at q80),
distinct from Model A's training-period thresholds (313.44, 73.16). Both sets are
emitted side by side in the regimes table.

Four-cell counts verified exactly: low/middle 888,165 (77.15%), high_both 197,377
(17.14%), high_ber_not_high_co2 32,856 (2.85%), high_co2_not_high_ber 32,844 (2.85%).

Off-diagonal profiles (vs population, over-representation ratios):

- high_ber_not_high_co2: electric main space heating 32.3% vs 17.3% (x1.87) -
  the electric-heating hypothesis is CONFIRMED; mains gas x1.70; heating oil nearly
  absent (x0.03); older stock (pre-1900 x2.56, 1900-1944 x2.16).
- high_co2_not_high_ber: the mirror image - solid-fuel heating 24.5% vs 4.1% (x6.0;
  Solid Multi-Fuel x6.7), heating oil 72.0% (x1.83), gas essentially absent (x0.002),
  electric x0.17; 1979-1993 stock x1.72.

65,700 dwellings (5.71%) flip classification between the two metrics, systematically by
fuel type. This is the evidence base for a combined BER+CO2 score over BER-only sorting.

## 5. Phase 3 - Technical Priority Score (script 23)

Scored dataset: `data/processed/ber_priority_score_native_v1.parquet` (1,151,242 rows).
Tables: `outputs/tables/priority_score_band_edges_native_v1.csv`,
`outputs/tables/priority_score_band_counts_native_v1.csv`,
`outputs/tables/priority_score_band_profiles_native_v1.csv`,
`outputs/tables/priority_score_sensitivity_native_v1.csv`.
Note: `reports/notes/priority_score_native_v1_notes.md`.

Formula (exact): `priority_score = w * r_ber + (1 - w) * r_co2`, w = 0.5, where r_ber /
r_co2 are full-dataset percentile ranks of the OBSERVED cleaned ratings (average-rank
ties). Bands P1 (top 20%, highest priority) to P5 via qcut quintiles; P1 edge
(0.795834, 1.0]. The rank machinery was verified to reproduce the Phase 2 cell counts
exactly, and P1 recomputed within the current cleaning variant equals the main P1
exactly.

- Bands land within 4 rows of exactly 20% each (230,246-230,250 rows).
- Strong gradient: P1 mean BER 443.1 / mean CO2 109.7 vs P5 mean BER 101.7 / mean CO2 20.6.
- P1 composition: Solid Multi-Fuel x4.37, Manufactured Smokeless Fuel x4.52, pre-1900
  x2.93, 1900-1944 x2.71 over-represented.

Sensitivity suite:

- Weights w in {0.3 ... 0.7}: Spearman >= 0.9974, P1 Jaccard >= 0.9435.
- Min-max raw-value basis vs percentile ranks: Spearman 0.9992, P1 Jaccard 0.9680.
- Outlier-cap interaction (Phase 1 variants): P1 Jaccard 0.9520-0.9916.
- BER-only comparison: Jaccard 0.8569; 17,751 dwellings enter P1 that a top-20%-by-BER
  sort would exclude, 17,735 leave - the quantified payoff of the combined score,
  linking directly to the Phase 2 off-diagonal cells.

## 6. Cross-Phase Integrity Chain

Every phase ran hard STOP checks before producing outputs; all passed:

1. Thresholds CSV matches known values 402.57 / 313.44 / 97.85 / 73.16 (scripts 20, 21).
2. Split sizes match 855,030 / 108,362 / 123,994 / 63,787 (scripts 20, 21).
3. Recomputed 2026 pre/post metrics match the existing scale-change table to 1e-8 (script 20).
4. Signature A test twin rate matches 76.71% (script 20).
5. Replayed current cleaning variant reproduces the cleaned file: row count 1,151,242,
   cleaning-log cap removals, and value order (script 21).
6. Recomputed current test metrics match the existing screening table to 1e-8 (script 21).
7. Four-cell counts match 888,165 / 197,377 / 32,856 / 32,844 and the EDA preview (script 22).
8. Priority-score ranks reproduce the Phase 2 high-BER / high-CO2 counts (230,233 /
   230,221), and current-variant P1 equals the main P1 (script 23).

## 7. Dissertation Claims

### Supported by these results

- The xlsx-based pilot under-represented assessment years 2013+ non-uniformly; the
  native text source is the only defensible basis for the temporal analysis (0.1).
- The six-feature HGB screen generalises across the 2026 scale change for BER targets;
  for CO2 targets the post-change PR-AUC drop is partly mechanical (prevalence) and
  partly genuine ranking degradation, on a small quarantined subgroup (0.2).
- The numeric BER/CO2 fields shifted after 24 May 2026, justifying the holdout
  quarantine design (0.2).
- Screening performance is not an artefact of feature-twin repetition: recall@20 for
  no-twin test records is within +/- 0.01 of the all-test value (0.3).
- LogisticRegression is a fair (one-hot) linear benchmark, and the HGB advantage over
  it is therefore meaningful (0.4).
- The cleaning cap choice does not drive results: thresholds, metrics, and selected
  top-20% sets are stable across tight/current/loose variants (Phase 1).
- BER and CO2 views disagree systematically by fuel type for 5.71% of the stock, so a
  combined score is materially different from BER-only sorting (Phase 2).
- A transparent rank-based combined score yields near-exact quintile bands, a strong
  rating gradient across bands, and is stable to weight, basis, and cap perturbations;
  it changes ~7.7% of the priority set relative to BER-only sorting, in the direction
  of high-emissions solid-fuel/oil stock (Phase 3).

### NOT supported (do not claim)

- Any statement about measured energy use, measured emissions, or actual savings -
  both ratings are modelled assessment outputs.
- Cost-effectiveness, retrofit feasibility, or abatement cost ranking - no cost inputs
  exist anywhere in the pipeline.
- Equity, fuel-poverty, or income-based prioritisation - explicitly out of scope.
- Dwelling-level statements - records are assessments; repeated assessments of one
  dwelling cannot be deduplicated in the public data (no address/MPRN).
- Strong CO2-screening claims on post-scale-change data - the post-change subgroup is
  small (6,821 rows) and shows genuine ranking degradation alongside the prevalence
  effect.
- Causal claims about dwelling characteristics - Model A and SHAP describe predictive
  associations in a coarse feature space, not causal effects.