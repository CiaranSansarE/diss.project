# Model A SHAP Native V1 Notes

## 1. Purpose

This reruns SHAP on the selected native_v1 Model A HGB classifiers after correcting the Excel truncation issue. The old xlsx-based SHAP outputs are proof-of-process only.

## 2. Models Explained

Main models:

- `high_ber_top_20_percent`
- `high_co2_top_20_percent`

Top-10 sensitivity models were also explained: `high_ber_top_10_percent`, `high_co2_top_10_percent`

## 3. Data and Sample

- Dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Modelling rows after excluding `construction_age < 0`: 1,151,173
- Training rows available for background sampling: 855,030
- Main split explained: 2025 test set (123,994 rows)
- SHAP background sample target: 1,000 rows
- SHAP 2025 test explanation sample target: 5,000 rows
- 2026 holdout/sensitivity rows: 63,787
- 2026 holdout SHAP sample target: 3,000 rows

## 4. Feature Set

The six Model A features are:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

## 5. SHAP Method

Saved fitted native_v1 pipelines were loaded from `outputs/models/`. The fitted preprocessing step was applied consistently before explanation, so SHAP was calculated on the same transformed inputs used by the HGB estimator. The transformed inputs map one-to-one back to the six original Model A features. TreeExplainer was attempted first; if it failed, a general SHAP explainer was attempted. Permutation importance was also calculated on a 10,000-row 2025 test sample as a robustness check.

Categorical variables are ordinal encoded for the HGB model, so global SHAP importance rankings are safer than exact category-level marginal-effect claims.

## 6. Global Importance Findings

Top SHAP features for `high_ber_top_20_percent`:

- `construction_period`: mean |SHAP| 1.858655 (rank 1)
- `mainwaterheatingfuel`: mean |SHAP| 0.809219 (rank 2)
- `groundfloorarea_sq_m`: mean |SHAP| 0.389606 (rank 3)
- `dwellingtypedescr`: mean |SHAP| 0.382818 (rank 4)
- `mainspaceheatingfuel`: mean |SHAP| 0.320711 (rank 5)

Top SHAP features for `high_co2_top_20_percent`:

- `construction_period`: mean |SHAP| 1.814630 (rank 1)
- `mainwaterheatingfuel`: mean |SHAP| 0.753372 (rank 2)
- `groundfloorarea_sq_m`: mean |SHAP| 0.681020 (rank 3)
- `mainspaceheatingfuel`: mean |SHAP| 0.566936 (rank 4)
- `dwellingtypedescr`: mean |SHAP| 0.360220 (rank 5)

## 7. BER vs CO2 Comparison

The comparison table `outputs/tables/model_a_shap_ber_vs_co2_comparison_native_v1.csv` records similarities and differences between the BER and CO2 top-20 rankings.

## 8. Feature-Risk Patterns

Headline feature-risk patterns from the 2025 test split:

- `construction_period`: highest headline mean predicted probability is `pre_1900` (0.6142).
- `construction_period`: highest headline mean predicted probability is `pre_1900` (0.5923).
- `mainspaceheatingfuel`: highest headline mean predicted probability is `Manufactured Smokeless Fuel` (0.9548).
- `dwellingtypedescr`: highest headline mean predicted probability is `Top-floor apartment` (0.2806).
- `groundfloorarea_sq_m`: highest headline mean predicted probability is `under_50` (0.5134).
- `groundfloorarea_sq_m`: highest headline mean predicted probability is `under_50` (0.4418).

## 9. Top-Risk Profiles

The top predicted 20 percent for `high_ber_top_20_percent` contains 24,799 test rows, with mean BER 328.13, median BER 293.97, mean CO2 74.75, and median CO2 62.81.

The top predicted 20 percent for `high_co2_top_20_percent` contains 24,799 test rows, with mean BER 330.07, median BER 294.28, mean CO2 78.13, and median CO2 66.99.

## 10. Interpretation Caution

SHAP explains the fitted model, not causal effects. BER and CO2 are modelled asset-performance outputs. The model does not predict actual household energy use or actual retrofit savings. Cost and equity are not included.

SHAP failures or fallbacks:

- None

## 11. Comparison With XLSX Proof-Of-Process SHAP

- `high_ber_top_20_percent`: top-five overlap with xlsx proof-of-process SHAP = 5/5.
- `high_co2_top_20_percent`: top-five overlap with xlsx proof-of-process SHAP = 5/5.

## 12. Next Step

After SHAP, run duplicate feature-twin leakage check and outlier sensitivity before creating the technical priority score.
