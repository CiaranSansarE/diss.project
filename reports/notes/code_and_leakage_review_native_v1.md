# Code and Leakage Review Native V1

## Purpose

This note records a leakage-focused review of the final native_v1 BER dissertation pipeline. It checks whether the Model A code uses only the intended low-information features, whether target thresholds are learned correctly, whether temporal splits avoid future information, and whether the existing leakage/sensitivity checks are adequate for dissertation writing.

This was a lightweight code and output review. The modelling, SHAP, EDA, and priority-score pipelines were not rerun.

## Review verdict

No material target leakage was found in the final native_v1 Model A pipeline.

The fitted Model A pipelines use only six restricted screening features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

The model does not use `berrating`, `co2rating`, `energyrating`, EPC/CPC, delivered-energy outputs, primary-energy outputs, CO2 component outputs, U-values, heating efficiencies, `assessment_year`, `flag_after_ber_scale_change`, `ventilationmethod`, `purposeofrating`, `floor_area_band`, or other high-information BER calculation fields as predictive inputs.

The main caveats are limitations, not evidence of code leakage:

- Exact repeated-dwelling leakage cannot be ruled out because the public dataset lacks a stable address/MPRN dwelling identifier.
- The 2026 BER display-scale change is real and should remain a sensitivity/holdout issue, especially for post-24-May-2026 records.
- The technical priority score uses observed cleaned `berrating` and `co2rating`, so it is an observed BER-based ranking, not a predictive model.

## Files reviewed

Final native pipeline scripts reviewed:

- `src/12_audit_native_ber_download_v1.py`
- `src/13_create_canonical_parquet_from_native_v1.py`
- `src/14_create_clean_dataset_from_native_v1.py`
- `src/15_compare_xlsx_v2_vs_native_v1.py`
- `src/16_rerun_eda_native_v1.py`
- `src/17_rerun_model_a_native_v1.py`
- `src/18_rerun_shap_native_v1.py`
- `src/19_duplicate_feature_twin_leakage_check_native_v1.py`
- `src/20_phase0_reporting_fixes_native_v1.py`
- `src/21_outlier_sensitivity_native_v1.py`
- `src/22_ber_co2_disagreement_native_v1.py`
- `src/23_priority_score_native_v1.py`

Key outputs reviewed:

- `outputs/tables/model_a_features_used_native_v1.csv`
- `outputs/tables/feature_group_inventory_native_v1.csv`
- `outputs/tables/model_a_train_thresholds_native_v1.csv`
- `outputs/tables/model_a_split_counts_native_v1.csv`
- `outputs/tables/model_a_encoding_audit_native_v1.csv`
- `outputs/tables/lr_encoding_audit_native_v1.csv`
- `outputs/tables/duplicate_feature_twin_summary_native_v1.csv`
- `outputs/tables/duplicate_feature_twin_model_performance_native_v1.csv`
- `outputs/tables/feature_twin_recheck_twin_rates_native_v1.csv`
- `outputs/tables/feature_twin_recheck_metrics_native_v1.csv`
- `outputs/tables/outlier_sensitivity_metrics_native_v1.csv`
- `outputs/tables/holdout_2026_prevalence_aware_metrics_native_v1.csv`

## Checks performed

### 1. Script syntax check

All 12 final native scripts parsed successfully with Python `ast.parse`.

This confirms the files are syntactically valid Python. It does not rerun the full analysis.

### 2. Feature-list leakage check

The declared Model A features in `outputs/tables/model_a_features_used_native_v1.csv` exactly match the six restricted features.

The feature inventory marks all six as:

- `feature_group = restricted_screening_features`
- `leakage_risk = low`
- `model_a_allowed = yes`

No direct targets or near-target fields appear in the Model A feature list. Specifically, none of these are used as predictive inputs:

- `berrating`
- `co2rating`
- `energyrating`
- `epc`
- `cpc`
- `totalprimaryenergyfact`
- `totalco2emissions`

### 3. Fitted model artifact check

The saved native_v1 fitted model pipelines were inspected for the main top-20 BER and CO2 classifiers.

The fitted LogisticRegression pipelines use:

- categorical transformer: `OneHotEncoder`
- categorical columns: `countyname`, `dwellingtypedescr`, `construction_period`, `mainspaceheatingfuel`, `mainwaterheatingfuel`
- numeric transformer: imputation/scaling pipeline
- numeric column: `groundfloorarea_sq_m`

The fitted HistGradientBoostingClassifier pipelines use:

- categorical transformer: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`
- categorical columns: `countyname`, `dwellingtypedescr`, `construction_period`, `mainspaceheatingfuel`, `mainwaterheatingfuel`
- numeric transformer: `SimpleImputer`
- numeric column: `groundfloorarea_sq_m`

No target, rating-band, EPC/CPC, U-value, efficiency, date, or scale-change fields were found in the fitted preprocessors.

### 4. Train-only threshold check

Binary high-risk labels are created using thresholds learned from the training split only:

- `high_ber_top_10_percent`: training threshold `berrating >= 402.57`
- `high_ber_top_20_percent`: training threshold `berrating >= 313.44`
- `high_co2_top_10_percent`: training threshold `co2rating >= 97.85`
- `high_co2_top_20_percent`: training threshold `co2rating >= 73.16`

The threshold table explicitly records: `threshold learned from training set only and applied unchanged to all other splits`.

This is the correct approach. It avoids using validation, test, or 2026 holdout distributions to define the target labels.

### 5. Temporal split check

The final Model A split table shows:

- Train: 855,030 rows, assessment years 2009-2023
- Validation: 108,362 rows, assessment year 2024
- Test: 123,994 rows, assessment year 2025
- Sensitivity holdout: 63,787 rows, assessment year 2026

No post-scale-change rows are present in train, validation, or test. The 6,821 post-scale-change rows are in the 2026 sensitivity holdout only.

This is appropriate for the scale-change issue.

### 6. Prediction-file check

The saved prediction files contain both context/evaluation columns and prediction columns. They include observed `berrating`, `co2rating`, and binary target labels for evaluation after prediction.

This is not leakage because these columns are not used in the `.fit()` calls. The Model A training code fits models using:

- `x_train = df.loc[df["split"].eq("train"), MAIN_FEATURES]`
- `model.fit(x_train, y_train)`

The target columns in prediction files are evaluation labels, not model inputs.

### 7. SHAP check

The native SHAP script loads saved native_v1 HGB pipelines and uses the same six Model A features. It recreates binary labels from saved training thresholds for explanation summaries and does not refit the models.

The script validates the feature set through the helper module before explanation.

SHAP therefore explains the already-fitted prediction function. It should not be described as causal evidence.

### 8. Feature-twin leakage sensitivity check

Because the public BER dataset has no stable public dwelling identifier, exact repeated-dwelling deduplication is not possible.

The feature-twin check found a high proxy twin rate:

- Main signature, test: 76.71% of rows had a training-set feature twin.
- Stricter signature, test: 40.42%.
- Loose signature, test: 97.72%.

This is important but not proof of leakage. The Model A feature space is deliberately coarse and the training set is very large, so many later records naturally share the same low-information signature as earlier records.

The no-twin test rows did not collapse in performance:

- `high_ber_top_20_percent`: no-twin recall@20 was 0.6871 vs all-test 0.6783.
- `high_co2_top_20_percent`: no-twin recall@20 was 0.7392 vs all-test 0.7485.

This supports the conclusion that Model A performance is not solely driven by repeated feature signatures. It should still be written as a limitation.

### 9. Outlier sensitivity check

Outlier-cap sensitivity was run across tight, current, and loose variants.

For HGB on the 2025 test split:

- `high_ber_top_20_percent` recall@20 ranged from 0.6685 to 0.6815.
- `high_co2_top_20_percent` recall@20 ranged from 0.7453 to 0.7507.

The ranking stability tables also show very high stability. This supports the conclusion that the main screening result is not an artefact of the chosen outlier caps.

### 10. 2026 scale-change sensitivity check

The 2026 post-scale-change subgroup shows weaker CO2 screening performance than the pre-scale-change 2026 subgroup:

- `high_co2_top_10_percent`: PR-AUC 0.5586 pre-change vs 0.2226 post-change.
- `high_co2_top_20_percent`: PR-AUC 0.6236 pre-change vs 0.3820 post-change.

This is not training leakage because post-scale-change rows are held out. It is a real temporal/scoring-system limitation that should be reported clearly.

## Code-quality notes

The final native pipeline is generally consistent and defensible for the dissertation scope.

One maintainability note: `src/18_rerun_shap_native_v1.py` imports helper functions from `src/10_model_a_shap_v1.py` and patches constants to native_v1 paths. This worked and the feature set is validated, but in a production project it would be cleaner to refactor shared SHAP helpers into a neutral module. For the dissertation, this is acceptable if documented.

One modelling note: HGB uses ordinal-encoded categorical variables. This is acceptable as a compact tree-model benchmark, but exact category-level marginal-effect claims should be avoided. The dissertation should focus on global feature importance, top-risk profiles, and robust qualitative patterns.

## Dissertation-safe wording

Safe wording:

> A leakage-focused review found no evidence that direct BER/CO2 targets, rating bands, EPC/CPC outputs, detailed DEAP result fields, U-values, efficiencies, or post-assessment scale-change flags were used as Model A predictors. Model A uses only six low-information dwelling/location characteristics, with high-risk thresholds learned from the 2009-2023 training period and applied unchanged to later years.

Limitation wording:

> Exact repeated-dwelling leakage cannot be ruled out because the public BER dataset does not include a stable dwelling identifier. A feature-twin sensitivity check found many later records sharing the same coarse feature signatures as training records; however, performance on rows without a training-set feature twin remained broadly similar, suggesting that results are not solely driven by repeated feature combinations.

Scale-change wording:

> The 24 May 2026 BER display-scale change materially affects the 2026 holdout subgroup. These records were excluded from model training and treated as a sensitivity issue rather than as headline generalisation evidence.

Priority-score wording:

> The technical priority score is an observed BER-based ranking using cleaned `berrating` and `co2rating`. It is not a predictive model and should not be interpreted as cost-effectiveness, equity targeting, or causal retrofit impact.

## Final recommendation

The code is suitable for the narrowed dissertation scope, provided the write-up keeps the following boundaries clear:

- Model A is a low-information screening model.
- BER/CO2 are modelled asset-performance outcomes, not measured household energy use.
- No cost-effectiveness or equity claims are supported by the current data.
- Exact repeated-dwelling leakage cannot be fully eliminated without a dwelling identifier.
- 2026 post-scale-change records should remain a sensitivity/holdout issue.

No code changes are required before dissertation writing based on this review.
