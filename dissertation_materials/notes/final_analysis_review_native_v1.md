# Final Analysis Review Native V1

## 1. Executive summary

This dissertation is a BER-based technical prioritisation study for Irish residential retrofit. It asks:

**Which dwelling characteristics best explain high modelled residential energy demand and CO2 emissions in Ireland, and can low-information BER features support transparent technical retrofit prioritisation?**

The project uses the SEAI National BER / BER Research Tool dataset. The final analysis uses the native text-source rebuild, not the old Excel workbook pipeline. The xlsx file was found to contain exactly 1,048,575 data rows, matching Excel's row limit minus one header row. The native text file contained 1,411,418 rows, recovering 362,843 raw records. All xlsx-based EDA, Model A and SHAP outputs are therefore proof-of-process only.

The completed native_v1 analysis now includes native raw audit, native canonical parquet creation, native cleaning, EDA, restricted low-information Model A screening, SHAP explainability, Phase 0 reporting fixes, duplicate feature-twin leakage checks, outlier-cap sensitivity, BER-vs-CO2 disagreement analysis, and a transparent technical priority score.

The main findings are coherent. Older construction periods, solid/peat/oil heating patterns, floor area, and dwelling type are associated with higher modelled BER/CO2 technical risk. A six-feature screening model identifies a large share of high modelled energy/emissions cases without using high-leakage BER technical outputs. SHAP confirms that the fitted model relies on interpretable housing-stock characteristics. BER and CO2 overlap strongly but not perfectly, and the disagreement is systematic by fuel type, so a combined BER/CO2 priority score adds value over BER-only sorting.

The final contribution is a reproducible, auditable BER-based technical prioritisation workflow: validate the native data source, clean the existing-dwelling records, describe modelled energy/emissions patterns, test low-information screening, explain it, stress-test it, and produce a transparent BER/CO2 rank-based priority score.

The project supports claims about modelled BER/DEAP asset-performance outputs and technical prioritisation. It does not support claims about measured household energy use, actual retrofit savings, cost-effectiveness, equity, fuel poverty, or causal retrofit impacts.

## 2. Final project scope

Final in-scope components:

- SEAI BER native data validation and cleaning.
- Native EDA of cleaned existing-dwelling BER records.
- Restricted low-information Model A screening.
- SHAP explainability for Model A.
- Robustness and sensitivity checks.
- BER-vs-CO2 disagreement analysis.
- Transparent BER/CO2 technical priority score.

Outside scope:

- Actual household energy use.
- Actual retrofit savings.
- Cost-effectiveness.
- Equity or fuel-poverty analysis.
- Causal claims.
- Exact dwelling-level deduplication.
- Policy allocation decisions without additional cost, feasibility, and equity data.

This should be stated plainly in the dissertation introduction, methodology and limitations chapters.

## 3. Data-source correction and audit trail

The old xlsx raw file had 1,048,575 rows. This exactly matched Excel's maximum row capacity minus the header row and was therefore a critical truncation warning.

The native text file had 1,411,418 rows, recovering 362,843 raw records. Phase 0 showed the recovered rows were not simply a clean chronological tail: 99.1% of recovered rows were in assessment years 2013 onwards, exactly the period most relevant to the temporal split. The xlsx pipeline therefore under-represented recent years and cannot be used as final evidence.

This correction strengthens the methodology because the issue was found before final write-up, documented transparently, and corrected by rebuilding the pipeline from the native source. The final project can now present data-source validation as a methodological strength rather than a hidden weakness.

## 4. Final data pipeline

Final native pipeline:

- Native raw file: `data/raw/BERPublicSearch (3)/BERPublicsearch.txt`
- Native canonical parquet: `data/interim/ber_canonical_all_columns_native_v1.parquet`
- Native cleaned dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Scored priority dataset: `data/processed/ber_priority_score_native_v1.parquet`

Key row counts:

- Native raw/canonical rows: 1,411,418
- Cleaned native rows: 1,151,242
- Model A modelling rows after excluding `construction_age < 0`: 1,151,173
- Priority score rows: 1,151,242

Scripts `src/13_create_canonical_parquet_from_native_v1.py` through `src/23_priority_score_native_v1.py` exist and form the current native_v1 production analysis chain.

## 5. Cleaning and validation review

Cleaning rules were transparent and defensible:

- Kept Existing ratings only.
- Removed non-positive BER.
- Removed negative CO2.
- Removed high-end target outliers under the current caps: BER > 1500 and CO2 > 500.
- Removed invalid, non-positive or extreme floor areas.
- Removed invalid future construction years and invalid assessment years.
- Set implausible technical values to missing where appropriate rather than deleting whole rows.

Final cleaned dataset statistics:

- Rows: 1,151,242
- Columns: 248
- Percent retained: 81.566340%
- Assessment-year range: 2009-2026
- Post-scale-change records: 6,821 / 0.592491%
- Mean `berrating`: 233.8933
- Median `berrating`: 202.3200
- Mean `co2rating`: 53.4915
- Median `co2rating`: 44.3500
- `construction_age < 0`: 69 records

The remaining limitations are manageable. The 69 negative-age records remain documented but are excluded from Model A modelling views. The high-end cap choice has now been sensitivity-tested and does not drive the screening conclusions.

## 6. Native EDA review

Native EDA supports the modelling and priority-score design.

Main findings:

- BER and CO2 are right-skewed; means are above medians.
- Older construction periods have higher modelled BER and CO2.
- `pre_1900`, `1900_1944`, and `1945_1978` are consistently high.
- Solid and peat fuels show high modelled CO2; examples include Sod Peat, Manufactured Smokeless Fuel, Solid Multi-Fuel and House Coal.
- Dwelling type and county patterns are descriptive and require caution.
- 2026 post-scale-change records differ descriptively from pre-change 2026 records.

EDA justifies a ranking/screening framing rather than exact continuous prediction. It also motivates the combined priority score: BER and CO2 are related but not identical technical signals.

## 7. Model A review

Model A tests whether six low-information dwelling features can screen for high modelled BER/CO2 cases.

Final features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

Temporal split:

- Train: assessment_year <= 2023, 855,030 rows
- Validation: assessment_year == 2024, 108,362 rows
- Test: assessment_year == 2025, 123,994 rows
- Sensitivity holdout: assessment_year == 2026, 63,787 rows

Targets were created using training-period thresholds only:

- BER top-10: 402.57
- BER top-20: 313.44
- CO2 top-10: 97.85
- CO2 top-20: 73.16

HistGradientBoostingClassifier was the selected primary screening model.

Key HGB test results:

| Target | Prevalence | Precision@10 | Recall@10 | Precision@20 | Recall@20 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `high_ber_top_10_percent` | 0.0665 | 0.4049 | 0.6093 | 0.2727 | 0.8205 | 0.5144 | 0.9223 |
| `high_ber_top_20_percent` | 0.1332 | 0.5925 | 0.4449 | 0.4517 | 0.6783 | 0.5828 | 0.8973 |
| `high_co2_top_10_percent` | 0.0548 | 0.3591 | 0.6558 | 0.2417 | 0.8826 | 0.5634 | 0.9379 |
| `high_co2_top_20_percent` | 0.1170 | 0.5718 | 0.4886 | 0.4380 | 0.7485 | 0.6180 | 0.9128 |

Model A is a screening model, not an exact BER/CO2 calculator. The moderate secondary regression R2 values support this framing.

## 8. SHAP explainability review

SHAP was rerun on the native_v1 HGB classifiers for the BER and CO2 top-20 models, with top-10 models also explained as sensitivity.

Top SHAP features for `high_ber_top_20_percent`:

- `construction_period`: mean |SHAP| 1.858655
- `mainwaterheatingfuel`: 0.809219
- `groundfloorarea_sq_m`: 0.389606
- `dwellingtypedescr`: 0.382818
- `mainspaceheatingfuel`: 0.320711

Top SHAP features for `high_co2_top_20_percent`:

- `construction_period`: mean |SHAP| 1.814630
- `mainwaterheatingfuel`: 0.753372
- `groundfloorarea_sq_m`: 0.681020
- `mainspaceheatingfuel`: 0.566936
- `dwellingtypedescr`: 0.360220

Native SHAP matched the old xlsx proof-of-process SHAP strongly: top-five overlap was 5/5 for both top-20 models. The native results should be used in the dissertation.

Interpretation caution: SHAP explains the fitted model predictions, not causal effects. Categorical variables are ordinal encoded for HGB, so global importance rankings are safer than exact category-level marginal-effect claims.

## 9. Robustness and sensitivity review

### 9.1 Phase 0 reporting fixes

Phase 0 did not retrain models or rebuild data. It fixed and strengthened reporting.

- Recovered-row year distribution: 362,843 recovered raw rows, with 99.1% in 2013 onwards.
- Prevalence-aware 2026 scale-change metrics: the CO2 top-10 PR-AUC drop is partly prevalence-driven and partly genuine ranking degradation.
- Numeric ratings shift after 24 May 2026, so 2026 post-change records remain sensitivity evidence.
- Feature-twin recheck: signed no-twin differences and prevalence were reported.
- LogisticRegression encoding audit confirmed it used OneHotEncoder, so it is a fair linear benchmark.

### 9.2 Feature-twin leakage check

Exact dwelling deduplication is impossible because the public BER data lacks a public address or MPRN. The feature-twin check is therefore a proxy sensitivity analysis.

Main test twin rates:

- Signature A, main model signature: 76.71%
- Signature B, stricter signature: 40.42%
- Signature C, loose signature: 97.72%

No-twin versus all-test recall@20 differences:

- `high_ber_top_20_percent`: +0.0088
- `high_co2_top_20_percent`: -0.0093

Interpretation: the twin rate is high because the six-feature space is deliberately coarse and the training set is large. Model A performance does not collapse on no-twin test rows, but the limitation must be reported.

### 9.3 Outlier-cap sensitivity

Three variants were tested:

- Tight: BER cap 1000, CO2 cap 300, 1,146,030 rows.
- Current: BER cap 1500, CO2 cap 500, 1,151,242 rows.
- Loose: uncapped high-end targets, 1,152,325 rows.

Thresholds and metrics were stable. Train top-20 thresholds moved only modestly:

- BER top-20: 310.72 / 313.44 / 313.95
- CO2 top-20: 72.57 / 73.16 / 73.29

Test recall@20 varied by at most about 0.013 across variants. Rank stability was very high: Spearman was at least 0.9967 across all pairs and targets, and at least 0.9988 for top-20 targets. Top-20% Jaccard overlap was 0.951-0.976.

Conclusion: screening conclusions are robust to high-end outlier-cap choice.

### 9.4 2026 scale-change sensitivity

The 2026 post-scale-change subgroup has 6,821 records. Its metrics are useful sensitivity evidence but should not be treated as the main test result.

The headline caveat is CO2 top-10: PR-AUC fell from 0.5586 pre-change to 0.2226 post-change, with prevalence falling from 0.0483 to 0.0325 and ROC-AUC falling from 0.9415 to 0.8992. This indicates both a prevalence effect and genuine ranking degradation. BER top-20 was much more stable.

## 10. BER-vs-CO2 disagreement review

The disagreement analysis uses full-dataset top-20 percentile ranks, which are distinct from Model A's training-period thresholds.

Threshold regimes:

- Full-dataset BER q80: 299.40; training-period BER q80: 313.44.
- Full-dataset CO2 q80: 69.47; training-period CO2 q80: 73.16.

Four-cell counts:

- `low_both_or_middle`: 888,165 rows / 77.15%
- `high_both`: 197,377 rows / 17.14%
- `high_ber_not_high_co2`: 32,856 rows / 2.85%
- `high_co2_not_high_ber`: 32,844 rows / 2.85%

The `high_ber_not_high_co2` cell is over-represented by electric and gas heating, including electric main space heating at 32.3% versus 17.3% overall. The electric-heating hypothesis is confirmed.

The `high_co2_not_high_ber` cell is the mirror case: solid-fuel and oil heating are strongly over-represented. Solid-fuel heating is 24.5% of the cell versus 4.1% overall, and heating oil is 72.0% of the cell.

This justifies a combined score rather than BER-only sorting. BER-only would miss some high-CO2 dwellings and over-prioritise some high-BER but lower-emissions cases.

## 11. Technical priority score review

The technical priority score is transparent and rank-based:

`priority_score = w * r_ber + (1 - w) * r_co2`

where:

- `r_ber` is the full-dataset percentile rank of observed cleaned `berrating`.
- `r_co2` is the full-dataset percentile rank of observed cleaned `co2rating`.
- Baseline `w = 0.5`.
- Ties use pandas average-rank method.
- P1-P5 bands are quintiles, with P1 as the highest-priority top 20%.

Band counts are nearly exact quintiles:

- P1: 230,249 rows, mean BER 443.1, mean CO2 109.70
- P2: 230,248 rows, mean BER 258.1, mean CO2 58.46
- P3: 230,246 rows, mean BER 203.4, mean CO2 44.36
- P4: 230,250 rows, mean BER 163.2, mean CO2 34.33
- P5: 230,249 rows, mean BER 101.7, mean CO2 20.61

P1 profile:

- P1 has a strong technical-risk gradient relative to lower bands.
- Solid Multi-Fuel, Manufactured Smokeless Fuel, `pre_1900`, and `1900_1944` are over-represented.
- The score remains descriptive and technical, not a cost or equity allocation rule.

Sensitivity checks:

- Weight perturbation w = 0.3 to 0.7: Spearman >= 0.9974; P1 Jaccard >= 0.9435.
- Min-max raw-value basis versus percentile ranks: Spearman 0.9992; P1 Jaccard 0.9680.
- Outlier-cap interaction: P1 Jaccard 0.9520-0.9916.
- BER-only comparison: Jaccard 0.8569.

Compared with BER-only ranking, 17,751 dwellings enter P1 and 17,735 dwellings leave P1. This is the concrete contribution of adding CO2 to the technical score.

## 12. Supported dissertation claims

The analysis supports these claims:

1. The xlsx file was truncated and native source rebuild was necessary.
2. The native BER dataset can support a transparent technical prioritisation framework.
3. Older dwellings and certain heating fuels are associated with higher modelled BER/CO2.
4. Low-information dwelling features can screen many high modelled BER/CO2 cases.
5. SHAP shows the model relies on interpretable housing-stock characteristics.
6. The Model A findings are robust to the major data-source correction.
7. The screening findings are robust to high-end outlier-cap sensitivity.
8. BER and CO2 identify overlapping but not identical priority groups.
9. A combined BER/CO2 priority score adds value beyond BER-only sorting.
10. The final priority score is transparent and stable across reasonable sensitivity checks.

## 13. Unsupported or explicitly excluded claims

The dissertation must not claim:

- Measured household energy use.
- Actual energy savings.
- Retrofit cost-effectiveness.
- Equity or fuel-poverty targeting.
- Causal effects of dwelling features.
- Exact duplicate-dwelling removal.
- Strong conclusions from post-scale-change 2026 CO2 performance.
- Policy allocation decisions without additional cost, equity, feasibility, and delivery data.

## 14. Writing-readiness assessment

The analysis is complete enough to start dissertation writing. The main methodological gap that would have blocked writing was the Excel truncation issue, and it has been corrected. The remaining risks are interpretation and presentation risks, not missing core analysis.

Results that should go in the main text:

- Native rebuild and why xlsx results are proof-of-process only.
- Final cleaned dataset summary.
- Main EDA patterns.
- Model A test performance.
- SHAP top features.
- One concise robustness/sensitivity summary.
- BER/CO2 disagreement summary.
- Priority-score formula and P1 profile.

Results that should go in appendices:

- Full cleaning logs.
- Full recovered-row year tables.
- Full feature-twin tables.
- Full outlier-cap sensitivity tables.
- Full priority-score sensitivity tables.
- Detailed category profiles.

What should be frozen now:

- Native data source and cleaned dataset version.
- Model A feature set.
- Training-threshold target definitions.
- HGB Model A selected model family.
- Priority score formula and baseline weight.
- Scope language excluding cost, equity, measured energy use and causal claims.

## 15. Recommended dissertation structure

1. Introduction
   - Explain retrofit-prioritisation motivation.
   - State the narrowed BER-based technical scope.
   - State research question and contributions.

2. Literature Review
   - BER/EPC data and retrofit prioritisation.
   - Irish BER/DEAP context.
   - Performance-gap caution.
   - Explainable ML and SHAP.
   - Limits of cost/equity claims without supporting data.

3. Data and Methodology
   - SEAI BER data source.
   - Excel truncation correction and native rebuild.
   - Cleaning rules and final cleaned dataset.
   - Model A feature design and leakage avoidance.
   - Temporal split and target construction.
   - Priority score formula.

4. Exploratory Data Analysis
   - Target skewness.
   - Construction-period patterns.
   - Heating-fuel patterns.
   - Dwelling-type and county caveats.
   - 2026 scale-change descriptive warning.

5. Model A Screening and Explainability
   - Model A design and metrics.
   - HGB test results.
   - 2026 sensitivity.
   - SHAP top features.
   - Feature-twin and outlier sensitivity summary.

6. Technical Priority Score
   - BER-vs-CO2 disagreement.
   - Combined score formula.
   - P1-P5 bands and P1 profile.
   - Sensitivity to weight, basis, caps and BER-only comparison.

7. Discussion and Limitations
   - What the framework can and cannot do.
   - BER modelled-output caveat.
   - No cost/equity/measured-use data.
   - Feature-twin and 2026 caveats.
   - Policy implications as decision support, not final allocation.

8. Conclusion
   - Answer the research question.
   - Summarise technical contribution.
   - Future work: costs, equity, measured-use validation, dwelling identifiers, and deployment.

## 16. Main-text vs appendix discipline

Main text should include:

- Native rebuild summary.
- Final cleaned dataset summary.
- Key EDA patterns.
- Model A test performance.
- SHAP top features.
- One robustness summary table.
- BER/CO2 disagreement summary.
- Priority score formula and P1 profile.

Appendices should include:

- Full cleaning logs.
- Full year distribution correction.
- Full feature-twin tables.
- Full outlier sensitivity tables.
- Full score sensitivity tables.
- Detailed category profiles.
- Additional model diagnostics.

The results chapter should not become a dump of every table. It should present the spine of the argument and push audit detail into appendices.

## 17. Final risks to manage in writing

Main writing risks:

- Overclaiming beyond BER modelled outputs.
- Confusing Model A training-threshold regimes with full-dataset priority-score regimes.
- Overloading the results chapter with sensitivity details.
- Treating SHAP causally.
- Treating county patterns as direct policy conclusions.
- Failing to explain the Excel truncation correction clearly.
- Underplaying the feature-twin limitation.
- Overstating post-scale-change 2026 CO2 performance.

The dissertation should use careful wording: technical priority, modelled BER/DEAP outputs, descriptive rankings, screening performance, and decision-support framework.

## 18. Final recommendation

The project should now move into dissertation writing. No further core analysis is genuinely required before drafting.

The final analysis package is complete: native data rebuild, cleaning, EDA, Model A, SHAP, robustness checks, disagreement analysis, and technical priority score are all present. Any further work should be limited to writing polish, table/figure selection, appendix organisation, and consistency checks. New modelling or extra scope should be avoided unless the supervisor explicitly requests it.

The strongest dissertation line is:

**The project develops and validates a transparent BER-based technical prioritisation framework using the full native SEAI BER dataset, showing that low-information dwelling characteristics can screen high modelled BER/CO2 cases and that a combined BER/CO2 score gives a more defensible technical priority ranking than BER-only sorting.**
