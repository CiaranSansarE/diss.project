# Pre-EDA Validation V2 Notes

## Dataset Used

- Cleaned v2 dataset: `data/processed/ber_clean_existing_v2.parquet`
- Feature inventory: `outputs/tables/feature_group_inventory_v2.csv`
- Rows: 824,395
- Columns: 245
- Assessment-year range: 2009-2026

This validation step did not modify the raw Excel file, the canonical parquet, or the cleaned v2 parquet. No EDA charts and no machine-learning models were created.

## Why This Validation Was Needed

Before EDA v2, the project needed a checkpoint to confirm that cleaned v2 is internally consistent, that feature leakage groupings are explicit, that temporal split options are feasible, and that the restricted Model A feature list matches the methodology correction.

This step protects the dissertation from moving into EDA or modelling with unresolved data-lineage, leakage, or split-design issues.

## Source-Notes Check

- `reports/notes/data_source_log.md` exists as a file: yes
- `reports/notes/canonical_extract_notes.md` exists as a file: yes
- `reports/notes/cleaning_v2_notes.md` exists as a file: yes

The source log now records the dataset name, source URL, raw file path, download date, workbook sheet, raw dimensions, canonical extract, and cleaned v2 working dataset.

## Feature Inventory Audit Result

- Feature inventory rows: 245
- Cleaned v2 columns: 245
- Unassigned cleaned columns: 0
- Duplicated feature-name rows: 0

Any unassigned columns should be reviewed before use in EDA or modelling.

## Unassigned Columns

- None

## Leakage Risk Counts

- low_leakage: 11
- medium_leakage: 206
- high_leakage: 28
- missing_or_blank_leakage_risk: 0
- other_values: 0

The feature inventory keeps targets, restricted screening features, optional full technical explanatory features, high-leakage variables, optional clustering fields, and priority-score fields separate.

## Focused dissertation scope

The core project is now a BER-based technical prioritisation dissertation. It uses the cleaned SEAI BER v2 dataset to describe modelled energy/CO2 patterns, build a restricted screening model, explain that model with SHAP, and create a transparent technical priority score. It does not claim actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

## Core vs optional components

Core:

- data validation and cleaning
- EDA v2
- restricted screening model / Model A
- SHAP on Model A
- BER-based technical priority score
- simple sensitivity checks

Optional/stretch:

- full technical Model B
- clustering/archetypes
- cost/equity overlays
- marginal abatement cost curves
- dashboard

The full technical explanatory model and clustering may still be attempted after the core dissertation is complete, but they are no longer required for the main dissertation argument.

## Uncertainty Penalty Findings

`uncertainty_penalty` has non-trivial variation and appears meaningful for uncertainty-aware EDA and sensitivity checks.

- Mean `uncertainty_penalty`: 0.060850684441317575
- Maximum `uncertainty_penalty`: 5.0

The detailed distribution is saved to `outputs/tables/pre_eda_v2_uncertainty_penalty_summary.csv`.

## Year-by-Year Data Distribution

The cleaned v2 dataset spans assessment years 2009-2026. Year-level counts, mean/median `berrating`, mean/median `co2rating`, and scale-change flags are saved to:

`outputs/tables/pre_eda_v2_year_counts.csv`

EDA v2 should inspect these counts before interpreting time trends or choosing final modelling splits.

## Scale-Change Issue

The cleaned v2 dataset contains 4,211 records after the 24 May 2026 BER display-scale change, equal to 0.510799% of cleaned v2.

These records remain in v2 but are flagged using `flag_after_ber_scale_change`. They should be visible in EDA and handled through sensitivity analysis before final modelling claims.

## Temporal Split Recommendation

Recommended provisional option: **Option B**

Option A places post-scale-change records in the main test set. Option B keeps 2025 as the main test year and treats 2026 as sensitivity/holdout.

The split comparison table is saved to:

`outputs/tables/pre_eda_v2_temporal_split_options.csv`

This is a pre-EDA recommendation, not a final modelling decision. Supervisor review is still appropriate before locking the split.

## Model A Whitelist Summary

Model A is the restricted low-information screening model.

- Main Model A features: 11
- Sensitivity-only Model A features: 1
- Output file: `outputs/tables/model_a_restricted_feature_whitelist_v1.csv`

The whitelist excludes BER targets, rating outputs, detailed U-values, heating efficiencies, output components, and renewable output fields.

## Model B Candidate Summary

Model B is the optional/stretch full technical explanatory model.

- Candidate Model B technical features: 77
- Output file: `outputs/tables/model_b_full_technical_candidate_features_v1.csv`

These features should be interpreted as explanatory or diagnostic for modelled BER/CO2 outcomes. They should not be presented as independent discovery of actual household energy use. Model B is no longer required for the main dissertation argument.

## High-Leakage Exclusion Warning

- High-leakage excluded features: 29
- Output file: `outputs/tables/high_leakage_excluded_features_v1.csv`

These features must not be used as predictors in Model A and should generally be excluded from predictive models because they are targets, rating outputs, or direct BER/DEAP calculation outputs.

## Model A Success Criteria

Model A is not primarily judged by matching the full technical model's R2. Its purpose is to test whether low-information features can screen for high-priority dwellings.

Recommended future evaluation metrics:

- top-decile recall for highest `berrating` dwellings
- top-quintile recall for highest `berrating` dwellings
- top-decile recall for highest `co2rating` dwellings
- top-quintile recall for highest `co2rating` dwellings
- precision in top-risk decile
- lift versus random targeting
- ROC-AUC for top-quartile high-energy classification
- ROC-AUC for top-quartile high-CO2 classification
- MAE/RMSE/R2 as secondary metrics only

If Model A has modest R2 but strong top-risk recall or lift, it can still be successful as a screening model.

## Scope correction: no unsupported cost/equity assumptions

The current v2 dataset contains BER asset-performance data but does not contain real retrofit cost, household income, deprivation, fuel poverty, or social-equity variables.

Therefore, the core dissertation will not claim cost-effective or equitable prioritisation. Cost and equity may be mentioned only as future research or optional later extensions if suitable datasets are added.

The current priority score will be a BER-based technical priority score, not a cost-effectiveness or equity score.

The score may use:

- observed cleaned `berrating`,
- observed cleaned `co2rating`,
- dwelling type,
- construction period,
- floor area,
- main space-heating fuel,
- `uncertainty_penalty`,
- `flag_after_ber_scale_change` for sensitivity.

The score should not use assumed retrofit costs, EUR per tonne CO2 avoided, household income, deprivation, or equity weighting unless those datasets are explicitly added later.

Future extensions could add:

- SEAI retrofit cost or grant assumptions,
- CSO SAPS or deprivation indicators,
- fuel-poverty or household vulnerability data.

## Final Recommendation

EDA v2 can proceed using `data/processed/ber_clean_existing_v2.parquet`, provided the focused BER-only technical scope is retained and any Model B, clustering, dashboard, MACC, or cost/equity work is treated as optional/stretch only. After EDA, the core stages are finalising Model A features, building Model A, evaluating top-risk screening performance, running SHAP on Model A, creating the BER-based technical priority score, and running simple sensitivity checks.
