# Phase 0 Reporting Fixes Native V1 Notes

## 1. Purpose

Four reporting-only corrections to already-completed native_v1 analyses. No model was
retrained, no dataset was rebuilt, and no existing output was modified. Script:
`src/20_phase0_reporting_fixes_native_v1.py`.

## 2. (0.1) Recovered-Rows Year Distribution

The native canonical has 1,411,418 rows; the old xlsx-derived canonical has
1,048,575 rows (the Excel row limit). The 362,843 recovered rows are
tabulated by assessment year in `outputs/tables/recovered_rows_year_distribution_native_v1.csv`.

Years contributing most recovered rows:

- 2025: native 161,057 vs xlsx 125,491 (+35,566 rows, 9.80% of all recovered rows)
- 2024: native 140,603 vs xlsx 108,953 (+31,650 rows, 8.72% of all recovered rows)
- 2023: native 127,271 vs xlsx 96,258 (+31,013 rows, 8.55% of all recovered rows)
- 2022: native 104,169 vs xlsx 74,966 (+29,203 rows, 8.05% of all recovered rows)
- 2014: native 69,138 vs xlsx 41,589 (+27,549 rows, 7.59% of all recovered rows)

Interpretation: the truncation was NOT a clean chronological cut. Assessment years up
to 2012 were nearly complete in the xlsx export (under ~2.3% of each year missing),
while every year from 2013 onwards lost between 22.1% and 39.9% of its
native rows - the largest relative losses sit in 2013-2017 and the largest absolute
losses in the high-volume recent years 2022-2025. 99.1% of all recovered rows fall
in assessment years 2013 onwards, so xlsx-based analyses under-represented exactly the
period the temporal split relies on, and not in a way a simple "rows ran out at the end"
story would predict. This is why the native text source is the only defensible basis
for the temporal split.

## 3. (0.2) Prevalence-Aware 2026 Scale-Change Comparison

Per-subgroup metrics (HGB scores from the saved holdout predictions; recomputed values
cross-checked exactly against `outputs/tables/model_a_2026_pre_post_scale_change_metrics_native_v1.csv`)
are in `outputs/tables/holdout_2026_prevalence_aware_metrics_native_v1.csv`.

- `high_ber_top_10_percent`: prevalence 0.0595 -> 0.0475, PR-AUC 0.5054 -> 0.2997, PR-AUC/prevalence 8.49 -> 6.31, ROC-AUC 0.9275 -> 0.9071
- `high_ber_top_20_percent`: prevalence 0.1241 -> 0.1037, PR-AUC 0.5768 -> 0.4755, PR-AUC/prevalence 4.65 -> 4.59, ROC-AUC 0.9019 -> 0.9015
- `high_co2_top_10_percent`: prevalence 0.0483 -> 0.0325, PR-AUC 0.5586 -> 0.2226, PR-AUC/prevalence 11.56 -> 6.84, ROC-AUC 0.9415 -> 0.8992
- `high_co2_top_20_percent`: prevalence 0.1075 -> 0.0699, PR-AUC 0.6236 -> 0.3820, PR-AUC/prevalence 5.80 -> 5.46, ROC-AUC 0.9178 -> 0.8947

Interpretation for the previously observed CO2 top-10 PR-AUC drop (0.5586 -> 0.2226):
realised prevalence fell from 0.0483 to 0.0325 (a 32.7% relative fall).
Because PR-AUC scales with prevalence, part of the drop is mechanical. The crude
prevalence-normalised view (PR-AUC / prevalence) fell from 11.56 to 6.84
(a 40.8% relative fall), and ROC-AUC - the prevalence-robust comparison -
moved from 0.9415 to 0.8992. So the post-change subgroup shows BOTH a
prevalence effect and a genuine ranking degradation; neither alone explains the full
PR-AUC drop. The post-change subgroup is also small (6,821 rows), so its metrics carry
wide uncertainty and should be reported as indicative only.

Numeric rating distributions pre/post (from the cleaned dataset, 2026 rows only;
`outputs/tables/holdout_2026_rating_distributions_pre_post_native_v1.csv`):

- `berrating`: mean 194.60 -> 183.40, median 167.97 -> 158.20, KS statistic 0.0544 (p = 4.22e-16)
- `co2rating`: mean 42.50 -> 36.68, median 34.86 -> 30.25, KS statistic 0.1093 (p = 8.23e-64)

The numeric `berrating` and `co2rating` fields therefore DO shift after 24 May 2026,
not only the displayed band: the post-change distributions sit lower and the KS tests
reject distributional equality. The dissertation should state that post-change records
were quarantined in the sensitivity holdout and never used for training, and that the
2026 post-change subgroup is evaluated separately for exactly this reason.

## 4. (0.3) Feature-Twin Check Re-Emission

Re-emitted with explicit signs, per-cohort n and realised prevalence, and recall@20 as
the headline metric: `outputs/tables/feature_twin_recheck_metrics_native_v1.csv` (metrics
and signed `without_twin_minus_all_rows` difference rows) and
`outputs/tables/feature_twin_recheck_twin_rates_native_v1.csv` (twin rates).

Signature A (main model signature) test twin rate: 76.71%.

Signed differences for Signature A on the test split (no-twin minus all-test):

- `high_ber_top_10_percent`: recall@20 difference (no-twin minus all-test) = -0.0210 (no-twin LOWER than all rows); PR-AUC difference = +0.1288; ROC-AUC difference = +0.0050
- `high_ber_top_20_percent`: recall@20 difference (no-twin minus all-test) = +0.0088 (no-twin HIGHER than all rows); PR-AUC difference = +0.1159; ROC-AUC difference = +0.0160
- `high_co2_top_10_percent`: recall@20 difference (no-twin minus all-test) = -0.0413 (no-twin LOWER than all rows); PR-AUC difference = +0.1563; ROC-AUC difference = +0.0075
- `high_co2_top_20_percent`: recall@20 difference (no-twin minus all-test) = -0.0093 (no-twin LOWER than all rows); PR-AUC difference = +0.1256; ROC-AUC difference = +0.0165

Framing: the 76.71% twin rate is a property of a deliberately coarse six-feature
space, not evidence of dwelling-level leakage. With six low-cardinality features
(county, dwelling type, construction period, rounded floor area, two fuels) over
855,030 training rows, most realistic feature combinations have already been observed
in training - exactly as expected when a feature space is far smaller than the number
of dwellings. The public dataset has no address or MPRN, so dwelling identity cannot be
checked; what matters for the screening claim is that recall@20 for records WITHOUT a
training-set twin remains close to the all-test value, which the table above reports
with explicit signs. PR-AUC differences between these cohorts partly reflect their
different realised prevalences (reported alongside every figure), so recall@20 is the
headline comparison.

## 5. (0.4) LogisticRegression Encoding Audit

Audit of saved Model A pipelines: `outputs/tables/lr_encoding_audit_native_v1.csv`.

Finding: the LogisticRegression baseline received **OneHotEncoder** categoricals
(`linear_preprocessor()` in `src/17_rerun_model_a_native_v1.py`), with median imputation
plus standard scaling for the numeric feature. HGB models use OrdinalEncoder, which is
appropriate for trees. LogisticRegression was therefore one-hot encoded and CAN be
described in the dissertation as a fair linear benchmark, not merely a sanity baseline.
No retraining is needed and the optional one-hot rerun question does not arise.

## 6. Caveats

- 0.1 compares year distributions, not matched rows; it shows where truncation bit, not
  which exact records were recovered.
- 0.2's PR-AUC / prevalence ratio is a crude normalisation; ROC-AUC is the principled
  prevalence-robust comparison and is reported alongside.
- 0.3 remains a proxy sensitivity check, not dwelling deduplication.
- All metrics reuse the saved predictions and training-set thresholds; nothing was
  recomputed from scratch except the tabulations themselves.
