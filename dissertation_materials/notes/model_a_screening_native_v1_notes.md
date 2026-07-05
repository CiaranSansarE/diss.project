# Model A Screening Native V1 Notes

## 1. Purpose

This reruns Model A on the full native SEAI text-source dataset after the Excel truncation issue was discovered. The previous xlsx-based Model A results are proof-of-process only.

## 2. Dataset and Modelling View

- Input dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Rows before modelling exclusions: 1,151,242
- `construction_age < 0` exclusions: 69
- Final modelling rows: 1,151,173
- 2026 is treated as a sensitivity holdout.

Split counts:

- train: 855,030 rows (74.27%)
- validation: 108,362 rows (9.41%)
- test: 123,994 rows (10.77%)
- sensitivity_holdout: 63,787 rows (5.54%)

## 3. Feature Set

Main Model A features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

High-leakage variables and detailed BER technical inputs are excluded because Model A is a restricted low-information screening model. It does not use `energyrating`, `berrating`, `co2rating`, EPC/CPC, delivered-energy components, primary-energy components, CO2 components, U-values, efficiencies, renewable output fields, `ventilationmethod`, year variables, `floor_area_band`, or `purposeofrating` as main predictors.

## 4. Target Construction

Training-derived thresholds:

- `high_ber_top_10_percent`: 402.5700 (training positive rate 0.1000)
- `high_ber_top_20_percent`: 313.4400 (training positive rate 0.2000)
- `high_co2_top_10_percent`: 97.8500 (training positive rate 0.1000)
- `high_co2_top_20_percent`: 73.1600 (training positive rate 0.2001)

Thresholds were learned from the training set only and applied unchanged to validation, test and 2026 holdout.

## 5. Primary Metrics

The primary task is high-priority top-risk screening. Realised prevalence, precision@10, precision@20, recall@10, recall@20, PR-AUC and ROC-AUC are central. Lift is reported as a targeting communication metric, but it is not independent from recall at a fixed selected fraction.

## 6. Main Validation Results

Best validation model for each target by PR-AUC, precision@20, recall@20 and ROC-AUC:

- `high_ber_top_10_percent`: average_precision: HistGradientBoostingClassifier (0.5064); precision_at_top_20_percent: HistGradientBoostingClassifier (0.2520); recall_at_top_20_percent: HistGradientBoostingClassifier (0.8316); roc_auc: HistGradientBoostingClassifier (0.9246)
- `high_ber_top_20_percent`: average_precision: HistGradientBoostingClassifier (0.5723); precision_at_top_20_percent: HistGradientBoostingClassifier (0.4266); recall_at_top_20_percent: HistGradientBoostingClassifier (0.6961); roc_auc: HistGradientBoostingClassifier (0.8997)
- `high_co2_top_10_percent`: average_precision: HistGradientBoostingClassifier (0.5455); precision_at_top_20_percent: HistGradientBoostingClassifier (0.2135); recall_at_top_20_percent: HistGradientBoostingClassifier (0.8881); roc_auc: HistGradientBoostingClassifier (0.9382)
- `high_co2_top_20_percent`: average_precision: HistGradientBoostingClassifier (0.6020); precision_at_top_20_percent: HistGradientBoostingClassifier (0.4012); recall_at_top_20_percent: HistGradientBoostingClassifier (0.7574); roc_auc: HistGradientBoostingClassifier (0.9126)

## 7. Main Test Results

Selected models are chosen by validation PR-AUC, with screening metrics reported on the test set:

- `high_ber_top_10_percent` using HistGradientBoostingClassifier: prevalence=0.0665, precision@10=0.4049, recall@10=0.6093, precision@20=0.2727, recall@20=0.8205, PR-AUC=0.5144, ROC-AUC=0.9223
- `high_ber_top_20_percent` using HistGradientBoostingClassifier: prevalence=0.1332, precision@10=0.5925, recall@10=0.4449, precision@20=0.4517, recall@20=0.6783, PR-AUC=0.5828, ROC-AUC=0.8973
- `high_co2_top_10_percent` using HistGradientBoostingClassifier: prevalence=0.0548, precision@10=0.3591, recall@10=0.6558, precision@20=0.2417, recall@20=0.8826, PR-AUC=0.5634, ROC-AUC=0.9379
- `high_co2_top_20_percent` using HistGradientBoostingClassifier: prevalence=0.1170, precision@10=0.5718, recall@10=0.4886, precision@20=0.4380, recall@20=0.7485, PR-AUC=0.6180, ROC-AUC=0.9128

## 8. 2026 Holdout and Scale-Change Sensitivity

Overall 2026 holdout selected-model results:

- `high_ber_top_10_percent` using HistGradientBoostingClassifier: precision@20=0.2430, recall@20=0.8342, PR-AUC=0.4816, ROC-AUC=0.9232
- `high_ber_top_20_percent` using HistGradientBoostingClassifier: precision@20=0.4213, recall@20=0.6914, PR-AUC=0.5617, ROC-AUC=0.8983
- `high_co2_top_10_percent` using HistGradientBoostingClassifier: precision@20=0.2052, recall@20=0.8797, PR-AUC=0.5332, ROC-AUC=0.9358
- `high_co2_top_20_percent` using HistGradientBoostingClassifier: precision@20=0.3960, recall@20=0.7655, PR-AUC=0.6040, ROC-AUC=0.9139

2026 pre/post 24 May 2026 scale-change comparison:

- `high_ber_top_10_percent`: pre recall@20=0.8455, post recall@20=0.8364, pre PR-AUC=0.5054, post PR-AUC=0.2997
- `high_ber_top_20_percent`: pre recall@20=0.6999, post recall@20=0.7313, pre PR-AUC=0.5768, post PR-AUC=0.4755
- `high_co2_top_10_percent`: pre recall@20=0.9027, post recall@20=0.7928, pre PR-AUC=0.5586, post PR-AUC=0.2226
- `high_co2_top_20_percent`: pre recall@20=0.7759, post recall@20=0.7673, pre PR-AUC=0.6236, post PR-AUC=0.3820

Performance appears materially different on the simple pre/post recall@20 comparison.

## 9. Regression Results

Regression is secondary and is included for calibration and context:

- `berrating` best validation model HistGradientBoostingRegressor: test R2=0.3907, MAE=75.4018, RMSE=105.8722
- `co2rating` best validation model HistGradientBoostingRegressor: test R2=0.4503, MAE=18.5780, RMSE=26.5827

## 10. Comparison With Previous XLSX-Based Proof-Of-Process Results

- `high_ber_top_10_percent`: native test recall@20 minus xlsx proof-of-process = -0.0040; ROC-AUC difference = 0.0007
- `high_ber_top_20_percent`: native test recall@20 minus xlsx proof-of-process = -0.0159; ROC-AUC difference = -0.0009
- `high_co2_top_10_percent`: native test recall@20 minus xlsx proof-of-process = -0.0098; ROC-AUC difference = -0.0006
- `high_co2_top_20_percent`: native test recall@20 minus xlsx proof-of-process = -0.0150; ROC-AUC difference = -0.0011

## 11. Interpretation Caution

Model A screens for high modelled BER/DEAP energy and CO2 cases. It does not predict actual household energy use. It does not estimate actual retrofit savings. It does not include cost or equity. BER/CO2 outcomes are modelled asset-performance outputs.

## 12. Next Step

If results are stable, rerun SHAP on the selected native_v1 HGB models, then proceed to duplicate feature-twin leakage check, outlier sensitivity, and technical priority score.

## Runtime Errors Or Skipped Models

- None
