# Model A Screening V1 Notes

## 1. Dataset and modelling view

- Input dataset: `data/processed/ber_clean_existing_v2.parquet`
- Modelling rows after excluding `construction_age < 0`: 824,327
- 2026 records are treated as sensitivity/holdout only.

Split counts:

- train: 603,453 rows (73.21%)
- validation: 81,268 rows (9.86%)
- test: 93,165 rows (11.30%)
- sensitivity_holdout: 46,441 rows (5.63%)

## 2. Feature set

Main Model A features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

`ventilationmethod`, year variables, `floor_area_band`, and `purposeofrating` are sensitivity-only and are not used in Model A screening v1.

No high-leakage BER output variables, detailed U-values, system efficiencies, delivered-energy components, primary-energy components, CO2 components, EPC/CPC, or renewable output fields are used as predictors.

## 3. Target construction

Top-risk thresholds were learned from the training set only and applied unchanged to validation, test and 2026 holdout.

- `high_ber_top_10_percent`: 397.5480 (training positive rate 0.1000)
- `high_ber_top_20_percent`: 310.6500 (training positive rate 0.2000)
- `high_co2_top_10_percent`: 96.9300 (training positive rate 0.1000)
- `high_co2_top_20_percent`: 72.8700 (training positive rate 0.2000)

## 4. Primary task

High-priority top-risk screening is the primary task. Continuous regression is secondary and supports interpretation/calibration only.

## 5. Main results

Best validation screening models by recall@20 and lift@20:

- `high_ber_top_10_percent`: HistGradientBoostingClassifier (recall@20=0.8374, lift@20=4.1871)
- `high_ber_top_20_percent`: HistGradientBoostingClassifier (recall@20=0.7089, lift@20=3.5446)
- `high_co2_top_10_percent`: HistGradientBoostingClassifier (recall@20=0.8965, lift@20=4.4825)
- `high_co2_top_20_percent`: HistGradientBoostingClassifier (recall@20=0.7749, lift@20=3.8744)

Test performance for those selected models:

- `high_ber_top_10_percent` using HistGradientBoostingClassifier: recall@20=0.8246, lift@20=4.1229, ROC-AUC=0.9216
- `high_ber_top_20_percent` using HistGradientBoostingClassifier: recall@20=0.6943, lift@20=3.4714, ROC-AUC=0.8982
- `high_co2_top_10_percent` using HistGradientBoostingClassifier: recall@20=0.8924, lift@20=4.4622, ROC-AUC=0.9385
- `high_co2_top_20_percent` using HistGradientBoostingClassifier: recall@20=0.7636, lift@20=3.8178, ROC-AUC=0.9140

2026 holdout/sensitivity performance for those selected models:

- `high_ber_top_10_percent` using HistGradientBoostingClassifier: recall@20=0.8399, lift@20=4.1993, ROC-AUC=0.9254
- `high_ber_top_20_percent` using HistGradientBoostingClassifier: recall@20=0.7040, lift@20=3.5197, ROC-AUC=0.8990
- `high_co2_top_10_percent` using HistGradientBoostingClassifier: recall@20=0.8943, lift@20=4.4713, ROC-AUC=0.9390
- `high_co2_top_20_percent` using HistGradientBoostingClassifier: recall@20=0.7753, lift@20=3.8759, ROC-AUC=0.9147

## 6. Interpretation caution

Model A screens for high modelled BER/DEAP energy and CO2 cases. It does not predict actual household energy use, does not claim actual retrofit savings, and does not include cost or equity.

## 7. Model errors or skipped models

- None

## 8. Next step

Review the results, select the final Model A model, and then run SHAP explainability on the selected Model A model.
