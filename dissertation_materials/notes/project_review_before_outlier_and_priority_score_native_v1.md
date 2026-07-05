# Project Review Before Outlier Sensitivity and Priority Score Native V1

## 1. Executive summary

This MSc Business Analytics dissertation is now a focused BER-based technical prioritisation project.

Current title:

**A BER-Based Technical Prioritisation Framework for Irish Residential Retrofit: Explainable Machine Learning Using the SEAI BER Dataset.**

Current research question:

**Which dwelling characteristics best explain high modelled residential energy demand and CO2 emissions in Ireland, and can low-information BER features support transparent technical retrofit prioritisation?**

The scope was narrowed because the SEAI BER dataset supports technical analysis of modelled asset-performance outcomes, but it does not contain real retrofit cost, household income, deprivation, fuel-poverty, equity, or measured household energy-use data. The project therefore does not claim cost-effectiveness, equity impact, actual household energy use, or actual retrofit savings.

The major data issue discovered so far was that the original Excel source had exactly 1,048,575 data rows, matching Excel's row limit minus one header row. A native text source was found and rebuilt into the current pipeline. The native file contains 1,411,418 raw records, adding 362,843 raw records beyond the Excel-limited source. The current final working dataset is now `data/processed/ber_clean_existing_native_v1.parquet`, with 1,151,242 cleaned rows and 248 columns.

Completed work includes raw-source audit, native canonical parquet creation, native cleaning, native-vs-xlsx comparison, native EDA, native Model A, native SHAP, and a duplicate feature-twin leakage proxy check. The main findings are stable: modelled BER and CO2 are right-skewed, older dwellings and solid/peat fuels are higher-risk in modelled terms, a six-feature low-information Model A screens high BER/CO2 cases well, and SHAP shows that Model A relies on interpretable housing-stock characteristics rather than high-leakage BER outputs.

Before final write-up, the project still needs the outlier-filter sensitivity check, BER-vs-CO2 disagreement analysis, the transparent BER-based technical priority score, priority-score sensitivity checks, results narrative, and limitations chapter.

## 2. Current dissertation scope

Core scope:

- SEAI BER native data validation and cleaning.
- EDA of cleaned existing-dwelling BER records.
- Model A restricted low-information screening model.
- SHAP explainability for Model A.
- Duplicate feature-twin leakage sensitivity.
- Outlier-filter sensitivity.
- BER-vs-CO2 disagreement analysis.
- Transparent BER-based technical priority score.
- Discussion and limitations.

Explicitly removed from the core:

- Cost-effectiveness.
- Equity and fuel-poverty analysis.
- Measured household energy use.
- Dashboard.
- Full Model B.
- Clustering.

These remain future-work options only unless real supporting datasets are added. For example, cost work would require credible retrofit cost or grant assumptions, and equity work would require income, deprivation, tenure, fuel-poverty, or household vulnerability data.

## 3. The major data-source correction

The previous raw workbook, `data/raw/BERPublicsearch (DATASET).xlsx`, contained 1,048,575 data rows and 211 columns. This is exactly Excel's row capacity of 1,048,576 rows minus a header row, which was a critical warning sign for likely truncation.

The native file, `data/raw/BERPublicSearch (3)/BERPublicsearch.txt`, contains 1,411,418 data rows and 211 original columns. This means the native source contains 362,843 additional raw records, or 34.603438% more rows than the Excel-limited file.

This mattered because incomplete raw data could affect temporal splits, EDA patterns, model performance, 2026 sensitivity checks, and the final technical priority score. The xlsx-based EDA, Model A, and SHAP outputs are now proof-of-process only. Final dissertation results must use the native text-source rebuild.

## 4. Native data pipeline

Native raw source:

- Path: `data/raw/BERPublicSearch (3)/BERPublicsearch.txt`
- Rows: 1,411,418
- Original columns: 211
- Format: tab-delimited text
- Encoding used in pipeline: `utf-8-sig`

Native canonical:

- Path: `data/interim/ber_canonical_all_columns_native_v1.parquet`
- Rows: 1,411,418
- Columns: 216
- Purpose: preserve all original BER columns from the native source and add audit helper fields.

Helper fields added:

- `DateOfAssessment_raw`
- `DateOfAssessment_parsed`
- `assessment_year`
- `flag_assessment_year_invalid`
- `flag_after_ber_scale_change`

Native cleaned dataset:

- Path: `data/processed/ber_clean_existing_native_v1.parquet`
- Final main working dataset for EDA, Model A, SHAP, sensitivity checks, and the technical priority score.

Native_v1 now replaces xlsx_v2 for final analysis.

## 5. Native cleaning summary

Cleaning rules:

- Kept `Existing` ratings only.
- Removed missing targets.
- Removed non-positive BER.
- Removed negative CO2.
- Removed `BerRating > 1500`.
- Removed `CO2Rating > 500`.
- Removed invalid, non-positive, and extreme floor areas.
- Removed future construction years.
- Removed invalid assessment years.
- Set implausible technical values to missing rather than removing rows.

Final native cleaned dataset summary:

- Final rows: 1,151,242
- Final columns: 248
- Percent retained: 81.566340%
- Assessment-year range: 2009-2026
- Post-scale-change records: 6,821 / 0.592491%
- Mean `berrating`: 233.8933
- Median `berrating`: 202.3200
- Mean `co2rating`: 53.4915
- Median `co2rating`: 44.3500
- `construction_age < 0` count: 69

The 69 negative construction-age records remain documented in the cleaned dataset but are excluded from Model A modelling views as a conservative quality filter.

## 6. Comparison against old xlsx-based v2

The old cleaned xlsx_v2 dataset had 824,395 rows. The native_v1 cleaned dataset has 1,151,242 rows, adding 326,847 cleaned records.

Target summaries changed moderately:

- Mean `berrating`: 229.2860 in xlsx_v2 to 233.8933 in native_v1.
- Median `berrating`: 199.3200 to 202.3200.
- Mean `co2rating`: 52.6317 to 53.4915.
- Median `co2rating`: 43.9100 to 44.3500.

The native rebuild did not overturn the broad analytical story, but it is now the only valid basis for final dissertation evidence. Previous xlsx-based EDA, Model A, and SHAP outputs are useful only as proof-of-process.

## 7. Native EDA findings

Target distributions:

- `berrating` and `co2rating` remain right-skewed.
- Mean values are greater than medians.
- Skewness is 2.5480 for `berrating` and 3.4663 for `co2rating`.
- Ranking and top-risk screening metrics remain appropriate.

Construction period:

- Older dwellings show higher modelled BER and CO2.
- Highest groups include `pre_1900`, `1900_1944`, and `1945_1978`.
- This pattern is intuitive but useful mechanism validation.

Heating fuel:

- Solid and peat fuels show the highest modelled CO2.
- Examples include Sod Peat, Manufactured Smokeless Fuel, Solid Multi-Fuel, and House Coal.

Dwelling type:

- Some small or generic categories appear high.
- Categories such as Apartment and House need count and median caution before headline interpretation.

County:

- County findings are descriptive only.
- They may reflect dwelling mix, fuel mix, construction age, floor area, assessment timing, and sample composition.

2026 scale-change:

- 2026 has 63,787 records.
- Post-scale-change records show different simple mean BER/CO2 values.
- 2026 should remain a sensitivity/holdout period rather than the main test period.

BER-vs-CO2 disagreement preview:

- `low_both_or_middle`: 888,165 rows / 77.15%
- `high_both`: 197,377 rows / 17.14%
- `high_ber_not_high_co2`: 32,856 rows / 2.85%
- `high_co2_not_high_ber`: 32,844 rows / 2.85%

This supports a combined BER/CO2 technical priority score rather than simply sorting by BER.

## 8. Native Model A design

Model A tests whether low-information observable features can screen for high modelled BER/CO2 cases.

Final six main features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

Sensitivity-only or not used in the main model:

- `ventilationmethod`
- `year_of_construction`
- `construction_age`
- `floor_area_band`
- `assessment_year`
- `purposeofrating`

The restricted feature set avoids target leakage, detailed BER technical inputs, and redundant encodings. It also aligns with the dissertation question: can a small number of transparent BER-derived dwelling characteristics support technical retrofit screening?

## 9. Native Model A training setup

Rows before modelling exclusions:

- 1,151,242

Excluded from modelling view:

- 69 records with `construction_age < 0`

Final modelling rows:

- 1,151,173

Temporal split:

- Train: 855,030
- Validation: 108,362
- Test: 123,994
- Sensitivity holdout 2026: 63,787

Targets:

- `high_ber_top_10_percent`
- `high_ber_top_20_percent`
- `high_co2_top_10_percent`
- `high_co2_top_20_percent`

Training thresholds:

- `high_ber_top_10_percent`: 402.5700
- `high_ber_top_20_percent`: 313.4400
- `high_co2_top_10_percent`: 97.8500
- `high_co2_top_20_percent`: 73.1600

Core metrics:

- Realised prevalence.
- Precision@10.
- Recall@10.
- Precision@20.
- Recall@20.
- PR-AUC.
- ROC-AUC.

Lift is reported only as a communication metric because at a fixed selected fraction it is mathematically linked to recall.

## 10. Native Model A results

HistGradientBoostingClassifier remains the selected primary Model A screening model.

`high_ber_top_10_percent` test results:

- Prevalence: 0.0665
- Precision@10: 0.4049
- Recall@10: 0.6093
- Precision@20: 0.2727
- Recall@20: 0.8205
- PR-AUC: 0.5144
- ROC-AUC: 0.9223

`high_ber_top_20_percent` test results:

- Prevalence: 0.1332
- Precision@10: 0.5925
- Recall@10: 0.4449
- Precision@20: 0.4517
- Recall@20: 0.6783
- PR-AUC: 0.5828
- ROC-AUC: 0.8973

`high_co2_top_10_percent` test results:

- Prevalence: 0.0548
- Precision@10: 0.3591
- Recall@10: 0.6558
- Precision@20: 0.2417
- Recall@20: 0.8826
- PR-AUC: 0.5634
- ROC-AUC: 0.9379

`high_co2_top_20_percent` test results:

- Prevalence: 0.1170
- Precision@10: 0.5718
- Recall@10: 0.4886
- Precision@20: 0.4380
- Recall@20: 0.7485
- PR-AUC: 0.6180
- ROC-AUC: 0.9128

Interpretation: Model A is not a precise BER/CO2 calculator. It is a useful screening model that identifies a large share of high modelled energy/emissions cases using only six low-information features.

## 11. Native Model A regression results

Secondary HGB regression results:

- `berrating` test R2: 0.3907
- `berrating` MAE: 75.4018
- `berrating` RMSE: 105.8722
- `co2rating` test R2: 0.4503
- `co2rating` MAE: 18.5780
- `co2rating` RMSE: 26.5827

Regression is secondary. Moderate R2 supports framing the dissertation around screening high-risk dwellings rather than exact continuous prediction.

## 12. 2026 holdout and scale-change sensitivity

Overall 2026 holdout performance remains broadly strong. However, performance differs between pre- and post-24 May 2026 records, especially for CO2 PR-AUC.

Examples:

- `high_co2_top_10_percent` PR-AUC drops from 0.5586 pre-scale-change to 0.2226 post-scale-change.
- `high_co2_top_20_percent` PR-AUC drops from 0.6236 pre-scale-change to 0.3820 post-scale-change.

Interpretation: 2026 should remain sensitivity evidence, not the main test period.

## 13. Native SHAP results

SHAP was rerun on native_v1 HGB classifiers and produced stable explanations.

Main top-20 BER SHAP ranking:

- `construction_period`: mean |SHAP| 1.858655
- `mainwaterheatingfuel`: 0.809219
- `groundfloorarea_sq_m`: 0.389606
- `dwellingtypedescr`: 0.382818
- `mainspaceheatingfuel`: 0.320711

Main top-20 CO2 SHAP ranking:

- `construction_period`: mean |SHAP| 1.814630
- `mainwaterheatingfuel`: 0.753372
- `groundfloorarea_sq_m`: 0.681020
- `mainspaceheatingfuel`: 0.566936
- `dwellingtypedescr`: 0.360220

Construction period dominates both models. Heating-fuel variables, floor area, and dwelling type also matter. SHAP supports the claim that the screening model uses interpretable housing-stock characteristics rather than high-leakage BER outputs.

Caution: SHAP explains model predictions, not causal effects. Categorical variables are ordinal encoded, so global importance rankings are safer than exact category-level marginal-effect claims.

## 14. Duplicate feature-twin leakage check

Purpose: the public BER dataset lacks a public address or MPRN, so exact duplicate dwelling identification is impossible. A feature-twin check was used as a proxy leakage sensitivity analysis.

Signatures:

- Signature A, main model signature: county, dwelling type, construction period, rounded floor area, space-heating fuel, and water-heating fuel.
- Signature B, stricter: Signature A plus year of construction.
- Signature C, loose: county, dwelling type, construction period, floor-area band, space-heating fuel, and water-heating fuel.

Main test twin rates:

- Signature A: 76.71%
- Signature B: 40.42%
- Signature C: 97.72%

The feature-twin rate is high, but partly expected because Model A uses broad low-information categories.

Performance sensitivity:

- `high_ber_top_20_percent`: no-twin test minus all-test recall@20 = 0.0088; PR-AUC difference = 0.1159.
- `high_co2_top_20_percent`: no-twin test minus all-test recall@20 = -0.0093; PR-AUC difference = 0.1256.

Conclusion: Model A performance does not appear to depend solely on records that share feature signatures with training data. However, the high feature-twin rate remains a limitation and should be reported transparently.

## 15. What has been completed

- [x] Topic selected and narrowed.
- [x] Cost/equity overclaims removed.
- [x] Key literature identified.
- [x] Excel truncation issue identified.
- [x] Native raw file audited.
- [x] Native canonical parquet created.
- [x] Native cleaned dataset created.
- [x] Native-vs-xlsx comparison completed.
- [x] Native EDA completed.
- [x] Native Model A rerun completed.
- [x] Native SHAP rerun completed.
- [x] Duplicate feature-twin leakage check completed.
- [ ] Outlier-filter sensitivity check.
- [ ] BER-vs-CO2 disagreement analysis.
- [ ] Technical priority score.
- [ ] Final results narrative.
- [ ] Discussion and limitations.
- [ ] Final dissertation write-up.

## 16. Remaining work plan

Immediate next steps:

1. Outlier-filter sensitivity check.
2. BER-vs-CO2 disagreement analysis.
3. Technical priority score.
4. Priority-score sensitivity checks.
5. Draft results chapter sections.
6. Draft discussion and limitations.
7. Final dissertation write-up.

Optional or future work only:

- Model B.
- Clustering.
- Dashboard.
- Cost/equity extension if real supporting datasets are added.

## 17. Current risks and limitations

- BER and CO2 are modelled asset-performance outputs, not measured household energy use.
- There is no retrofit cost data.
- There is no equity, deprivation, household income, tenure, or fuel-poverty data.
- BER records may not be a random sample of all Irish dwellings.
- Repeated dwelling assessments cannot be perfectly identified without public address or MPRN.
- The feature-twin rate is high and must be reported.
- 2026 post-scale-change performance differs, so 2026 remains sensitivity only.
- Outlier treatment still needs sensitivity testing.
- SHAP is not causal.
- County findings are descriptive only.

## 18. Why the project is still strong after the Excel correction

The Excel truncation issue was serious, but it was identified and corrected before final analysis. The native full-source rerun recovered 326,847 additional cleaned rows. Native EDA, Model A, and SHAP findings remained broadly stable after the rebuild. This strengthens the dissertation because data-source validation became an explicit part of the methodology rather than a hidden weakness.

The corrected pipeline also gives a cleaner audit trail: raw native text source, native canonical parquet, native cleaned dataset, native EDA, native Model A, native SHAP, and native sensitivity checks all now align.

## 19. Decision before moving forward

The project should now proceed to the outlier-filter sensitivity check. This is required before the technical priority score because the dissertation focuses on high-priority dwellings, so the treatment of extreme high BER/CO2 values must be justified.

## 20. Questions for review

- Am I comfortable treating all xlsx-based outputs as proof-of-process only?
- Does native_v1 now clearly replace xlsx_v2?
- Are the Model A results strong enough after the native rebuild?
- Is the feature-twin limitation handled transparently?
- Is 2026 correctly treated as sensitivity rather than main test?
- Is the next step clearly the outlier-filter sensitivity check?
- Is there any remaining methodological issue that should be addressed before the technical priority score?
