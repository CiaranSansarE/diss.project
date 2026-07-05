# Outlier-Filter Sensitivity Check Native V1 Notes

## 1. Purpose

Tests whether the native_v1 screening results depend on the target outlier caps used in
cleaning (current rule: BerRating > 1500 and CO2Rating > 500 removed). Script:
`src/21_outlier_sensitivity_native_v1.py`.

## 2. Design

Three cleaning variants were rebuilt from the canonical parquet changing ONLY the target
caps; every other cleaning rule was replayed identically by importing script 14's
preprocessing functions. The current variant was verified to reproduce the existing
cleaned file exactly (row count 1,151,242, cap-removal counts from the cleaning
log, value order, split sizes, and all four persisted training thresholds) before any
variant was used. The current baseline model was NOT retrained: its metrics are
recomputed from the saved test predictions and cross-checked against the existing
screening table. Tight and loose variants retrain the same HGB specification
(`classifier_specs()` from script 17, random_state 42) on their own train split with
their own training-set thresholds.

## 3. Variants

- `tight` (BER cap 1000.0, CO2 cap 300.0): 1,146,030 cleaned rows; cap removals BER 5,511 / CO2 792; train thresholds top-20 BER 310.72, top-20 CO2 72.57
- `current` (BER cap 1500.0, CO2 cap 500.0): 1,151,242 cleaned rows; cap removals BER 1,083 / CO2 1; train thresholds top-20 BER 313.44, top-20 CO2 73.16
- `loose` (BER cap none, CO2 cap none): 1,152,325 cleaned rows; cap removals BER 0 / CO2 0; train thresholds top-20 BER 313.95, top-20 CO2 73.29

Full per-variant detail: `outputs/tables/outlier_sensitivity_variant_summary_native_v1.csv`.

## 4. Test-Split Screening Metrics

- `high_ber_top_20_percent` / `tight`: recall@20 0.6685, precision@20 0.4447, PR-AUC 0.5643, ROC-AUC 0.8938 (test prevalence 0.1330)
- `high_ber_top_20_percent` / `current`: recall@20 0.6783, precision@20 0.4517, PR-AUC 0.5828, ROC-AUC 0.8973 (test prevalence 0.1332)
- `high_ber_top_20_percent` / `loose`: recall@20 0.6815, precision@20 0.4547, PR-AUC 0.5893, ROC-AUC 0.8983 (test prevalence 0.1334)
- `high_co2_top_20_percent` / `tight`: recall@20 0.7453, precision@20 0.4350, PR-AUC 0.6029, ROC-AUC 0.9100 (test prevalence 0.1167)
- `high_co2_top_20_percent` / `current`: recall@20 0.7485, precision@20 0.4380, PR-AUC 0.6180, ROC-AUC 0.9128 (test prevalence 0.1170)
- `high_co2_top_20_percent` / `loose`: recall@20 0.7507, precision@20 0.4406, PR-AUC 0.6233, ROC-AUC 0.9134 (test prevalence 0.1174)

All four targets (including top-10, retrained as well since training cost was small):
`outputs/tables/outlier_sensitivity_metrics_native_v1.csv`.

## 5. Rank Stability Across Variants

Computed on the test rows common to all variants (= the tight variant's test rows,
since the variants are nested filters). Spearman is on raw model scores; Jaccard is on
the top-20% / top-10% selections within the common universe.

- `high_ber_top_20_percent` / `tight_vs_current`: Spearman 0.9988, top-20% Jaccard 0.9509, top-10% Jaccard 0.9323
- `high_ber_top_20_percent` / `current_vs_loose`: Spearman 0.9989, top-20% Jaccard 0.9594, top-10% Jaccard 0.9432
- `high_ber_top_20_percent` / `tight_vs_loose`: Spearman 0.9988, top-20% Jaccard 0.9548, top-10% Jaccard 0.9368
- `high_co2_top_20_percent` / `tight_vs_current`: Spearman 0.9990, top-20% Jaccard 0.9572, top-10% Jaccard 0.9478
- `high_co2_top_20_percent` / `current_vs_loose`: Spearman 0.9992, top-20% Jaccard 0.9607, top-10% Jaccard 0.9449
- `high_co2_top_20_percent` / `tight_vs_loose`: Spearman 0.9990, top-20% Jaccard 0.9609, top-10% Jaccard 0.9582

Full table: `outputs/tables/outlier_sensitivity_rank_stability_native_v1.csv`.

## 6. Verdict

VERDICT: the screening conclusions are ROBUST to the outlier-cap choice. Across tight (1000/300), current (1500/500) and loose (uncapped) variants, the lowest Spearman rank correlation of test scores is 0.9988, the lowest top-20% Jaccard overlap is 0.9509, and recall@20 varies by at most 0.0129. The cap choice removes a tiny number of extreme records and does not change which dwellings the screen selects.

## 7. Caveats

- Thresholds for tight/loose are recomputed from each variant's own training split (by
  design, since the cap changes the training distribution); the persisted current
  thresholds were not modified.
- Retrained variant models are saved separately as
  `outputs/models/model_a_hgb_<target>_<variant>_outlier_native_v1.joblib` and do not
  replace the production Model A artefacts.
- Variant row memberships (canonical_row_id with ratings) are saved to
  `outputs/model_outputs/outlier_variant_rows_<variant>_native_v1.parquet` for reuse by
  the priority-score cap-interaction sensitivity check.
