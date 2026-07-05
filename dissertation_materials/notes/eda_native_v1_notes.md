# EDA Native V1 Notes

## 1. Purpose

This reruns EDA on the full native SEAI text-source dataset after the Excel truncation issue was discovered. The previous xlsx-based EDA, Model A and SHAP results are now proof-of-process only.

## 2. Dataset used

- Dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Rows: 1,151,242
- Columns: 248
- Assessment-year range: 2009-2026
- Post-scale-change records: 6,821 (0.592491%)
- `construction_age < 0` records: 69 (0.005994%)

BER and CO2 are modelled BER/DEAP asset-performance outputs, not measured household energy use.

## 3. Why Previous EDA Is Provisional

The previous EDA used an Excel-truncated source with fewer rows. Native_v1 replaces xlsx_v2 as the main working dataset for final EDA, Model A, SHAP and the later technical priority score.

## 4. Target Distribution

- Mean `berrating`: 233.8933
- Median `berrating`: 202.3200
- Skewness `berrating`: 2.5480
- Mean `co2rating`: 53.4915
- Median `co2rating`: 44.3500
- Skewness `co2rating`: 3.4663

The means remain above the medians, showing right-tailed modelled energy and emissions distributions. Ranking and top-risk screening metrics therefore remain appropriate for Model A.

## 5. Construction-Period Findings

Highest mean `berrating` construction periods:

- pre_1900 (392.69, n=36,304)
- 1900_1944 (370.02, n=127,919)
- 1945_1978 (274.29, n=252,723)
- 1979_1993 (223.09, n=180,718)
- 1994_2005 (190.51, n=402,293)

Highest mean `co2rating` construction periods:

- pre_1900 (92.07, n=36,304)
- 1900_1944 (87.34, n=127,919)
- 1945_1978 (63.73, n=252,723)
- 1979_1993 (52.23, n=180,718)
- 1994_2005 (42.13, n=402,293)

The older-period pattern is intuitive and useful as mechanism validation, while still reflecting modelled BER inputs rather than measured energy behaviour.

## 6. Heating-Fuel Findings

Main space-heating fuel categories with the highest mean modelled CO2:

- Sod Peat (165.07, n=1,104)
- Manufactured Smokeless Fuel (159.47, n=7,405)
- Solid Multi-Fuel (156.13, n=32,880)
- House Coal (154.42, n=2,539)
- Heating Oil (58.59, n=452,306)

These are BER/DEAP emissions patterns and should be described as modelled asset-performance evidence.

## 7. Dwelling-Type Findings

Dwelling types with the highest mean `berrating`:

- Apartment (294.24, n=1,728)
- House (271.78, n=23,395)
- Top-floor apartment (262.35, n=60,823)
- Ground-floor apartment (251.39, n=57,108)
- End of terrace house (248.37, n=80,747)

Dwelling types with the highest mean `co2rating`:

- House (68.49, n=23,395)
- Apartment (67.91, n=1,728)
- Detached house (58.36, n=389,286)
- End of terrace house (54.90, n=80,747)
- Mid-terrace house (52.88, n=158,304)

Small or generic categories such as Basement Dwelling, Apartment and House should not be overinterpreted unless count and median support the mean.

## 8. County Findings

Top counties by mean `berrating`:

- Dublin 7 (292.33, n=15,310)
- Dublin 6 (286.67, n=10,567)
- Dublin 3 (274.26, n=10,814)
- Dublin 8 (264.97, n=17,258)
- Co. Roscommon (264.25, n=15,632)

Top counties by mean `co2rating`:

- Co. Roscommon (66.92, n=15,632)
- Co. Leitrim (65.59, n=9,590)
- Co. Offaly (65.39, n=16,665)
- Co. Mayo (64.70, n=33,584)
- Co. Tipperary (62.80, n=39,053)

County results are descriptive. They may reflect dwelling mix, heating fuel, construction age, floor area, assessment timing and sample composition.

## 9. Temporal Split

Option B split counts:

- train: 855,080 rows (74.27%)
- validation: 108,381 rows (9.41%)
- test: 123,994 rows (10.77%)
- sensitivity_holdout: 63,787 rows (5.54%)

This remains viable because the dataset has substantial train, validation and test periods, while 2026 can be held out for sensitivity around the BER display-scale change.

## 10. 2026 Scale-Change Check

- 2026_pre_scale_change_or_unflagged: 56,966 rows, mean BER 194.60, mean CO2 42.50
- 2026_post_scale_change: 6,821 rows, mean BER 183.40, mean CO2 36.68

Simple comparison note: numeric targets appear materially different on a simple descriptive mean comparison

## 11. BER vs CO2 Disagreement Preview

Disagreement category counts:

- low_both_or_middle: 888,165 rows (77.15%)
- high_both: 197,377 rows (17.14%)
- high_ber_not_high_co2: 32,856 rows (2.85%)
- high_co2_not_high_ber: 32,844 rows (2.85%)

The presence of records that are high BER but not high CO2, and high CO2 but not high BER, supports creating a combined BER/CO2 technical priority score later rather than simply sorting by BER.

## 12. Model A Readiness

The six main Model A features are available and usable:

- countyname: 0 missing (0.0000%), 55 unique values
- dwellingtypedescr: 0 missing (0.0000%), 11 unique values
- construction_period: 0 missing (0.0000%), 8 unique values
- groundfloorarea_sq_m: 0 missing (0.0000%), 56,687 unique values
- mainspaceheatingfuel: 17,915 missing (1.5561%), 19 unique values
- mainwaterheatingfuel: 17,915 missing (1.5561%), 18 unique values

The native_v1 dataset contains 69 records where `construction_age < 0`. These remain documented in the cleaned dataset but should be excluded from the Model A modelling view.

## 13. Next Step

Rerun Model A on native_v1 using the same restricted low-information feature set and updated metrics reporting, including realised test prevalence, precision@10, precision@20, recall@10, recall@20, PR-AUC and ROC-AUC.
