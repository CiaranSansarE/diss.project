# Project History and Current Status Review

## 1. Executive summary

This MSc Business Analytics dissertation is now a focused BER-based technical prioritisation project. The current title is:

**A BER-Based Technical Prioritisation Framework for Irish Residential Retrofit: Explainable Machine Learning Using the SEAI BER Dataset.**

The current research question is:

**Which dwelling characteristics best explain high modelled residential energy demand and CO2 emissions in Ireland, and can low-information BER features support transparent technical retrofit prioritisation?**

The project uses the SEAI BER Research Tool / National BER Dataset to study modelled residential asset-performance outcomes. The core outcomes are `berrating` and `co2rating`. These are BER/DEAP modelled outputs, not measured household energy use. The dissertation therefore does not claim actual household energy consumption, actual retrofit savings, cost-effectiveness, or equity impacts.

The scope was narrowed because the current dataset does not contain real retrofit costs, household income, deprivation, tenure, fuel-poverty outcomes, or measured energy-use data. Earlier wording around cost-effective and equitable prioritisation was removed from the core scope. Cost and equity can still be discussed as future extensions if suitable data is added later.

The data pipeline is now mature. The raw Excel workbook is preserved unchanged. A full canonical all-column parquet extract was created as a safety-net derived copy. Cleaned v2 is the main working dataset for EDA, Model A, SHAP, and the upcoming technical priority score. Cleaned v2 contains 824,395 rows and 245 columns after transparent exclusions and quality checks.

EDA v2 confirmed expected building-stock patterns. `berrating` and `co2rating` are right-skewed, older construction periods have higher modelled BER and CO2 outcomes, and solid/peat fuels are associated with higher modelled CO2 ratings. These EDA findings are useful mechanism validation, but the EDA is not the main contribution by itself.

Model A was designed as a restricted low-information screening model. It uses only six main features: county, dwelling type, construction period, floor area, main space-heating fuel, and main water-heating fuel. It avoids detailed BER technical inputs and high-leakage BER/DEAP outputs. The primary task is top-risk screening rather than exact continuous prediction.

Model A screening v1 produced strong results. HistGradientBoostingClassifier was the best primary screening model across all four binary targets. On the 2025 test set, recall@20 was 0.8246 for BER top 10%, 0.6943 for BER top 20%, 0.8924 for CO2 top 10%, and 0.7636 for CO2 top 20%. Lift@20 ranged from 3.4714 to 4.4622. The 2026 sensitivity holdout was stable and close to the 2025 test results.

SHAP explainability has also been completed for the selected HGB screening models. For both BER and CO2 top-20 models, construction period is the most important global feature. Heating and water-heating fuel, floor area, and dwelling type also matter. This supports the argument that the restricted model is relying on interpretable housing-stock features rather than hidden high-leakage BER outputs.

The immediate remaining core task is to create the transparent BER-based technical priority score. This score should use observed cleaned BER and CO2 outputs, not Model A predictions. Model A supports the screening and explainability argument; the priority score should remain transparent, auditable, and clearly technical rather than cost/equity based.

## 2. Current dissertation scope

The core dissertation is:

- SEAI BER data validation and cleaning.
- EDA of cleaned existing-dwelling BER data.
- Model A restricted low-information screening model.
- SHAP explainability for Model A.
- Transparent BER-based technical priority score.
- Simple sensitivity checks.

Optional or stretch components are:

- Lightweight Model B benchmark ceiling.
- Clustering or archetypes.
- Cost/equity overlays.
- Dashboard.
- Marginal abatement or cost-effectiveness analysis.

The project does not claim actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts because the current dataset does not contain the required supporting variables. Cost/equity work would require real supporting data such as retrofit costs, grants, income, deprivation, tenure, fuel-poverty, or household vulnerability measures.

## 3. Evolution of the project

The initial broad idea was to use Irish BER data for residential retrofit prioritisation. Early language included cost-effectiveness and equity because those are important policy concerns in retrofit allocation.

The first major scope correction removed cost-effectiveness and equity from the core dissertation. The SEAI BER dataset contains asset-performance and dwelling-description data, but it does not contain actual retrofit cost, household income, deprivation, tenure, measured energy use, or fuel-poverty outcomes. Keeping those claims would have introduced unsupported assumptions.

The second major correction was target leakage. Predicting BER/CO2 from detailed BER calculator inputs risks reconstructing the BER/DEAP calculation rather than testing useful low-information screening. Model A was therefore created as a restricted screening model using only a small set of observable or low-information features.

The final focused direction is now:

- quantify BER/CO2 patterns in cleaned existing dwellings,
- test whether low-information features can screen high modelled energy/emissions cases,
- explain the fitted screening model using SHAP,
- create a transparent BER-based technical priority score.

## 4. Core academic papers and how they shaped decisions

**Which homes, where first? (2026)** is the broad methodological blueprint. It supports the idea of EPC/BER data, explainable machine learning, prioritisation, and decision support. This project adapts that blueprint carefully: the dissertation keeps the ML, SHAP, and priority-ranking structure, but avoids target leakage and does not overclaim cost/equity impacts.

**Raushan et al. (2024)** is the Irish BER validation anchor. It supports treating data audit, cleaning logs, canonical extraction, quality flags, and reproducible lineage as formal methodology stages rather than preliminary housekeeping.

**Coyne & Denny (2021)** is the conceptual guardrail. It supports the distinction between BER/EPC asset ratings and measured household energy use. This is why `berrating` and `co2rating` are framed as modelled asset-performance outcomes, not actual consumption or realised retrofit savings.

Supporting papers recorded in the project notes include:

- Meles, Farrell & Curtis (2023), supporting performance-gap caution.
- Lynch, Tovar Reanos & Farrell (2026), supporting Irish heat-decarbonisation policy context.
- Curtis, Grilli & Lynch (2024), supporting delivery-barrier and feasibility context.
- Kren et al. (2025), supporting later tenure, finance, and equity overlays if data is added.
- Alrasheed & Mourshed (2024), supporting optional clustering/archetype methods.
- Chen et al. (2023), supporting interpretable machine learning and SHAP-style explanation.

## 5. Data source and pipeline

Raw Excel:

- Path: `data/raw/BERPublicsearch (DATASET).xlsx`
- Source of record.
- Preserved unchanged.
- Sheet: `BERPublicsearch`
- Raw data rows: 1,048,575
- Raw columns: 211
- Raw file size: 883,700,584 bytes / 842.8 MiB
- Download date: 05/06/2026

Canonical parquet:

- Path: `data/interim/ber_canonical_all_columns.parquet`
- Created as a full safety-net derived extract.
- Preserves all original SEAI columns plus helper fields.
- Prevents the project being locked into an early narrow selected extract.

Cleaned v2:

- Path: `data/processed/ber_clean_existing_v2.parquet`
- Main working dataset.
- Used for EDA, Model A, SHAP, and the upcoming priority score.

Cleaning v1 is superseded. It should be treated only as a pilot/proof-of-process cleaning run.

## 6. Cleaning and validation history

The initial audit confirmed the raw file, profiled the workbook safely, created a column inventory, and checked sample missingness and data types without loading the full Excel workbook blindly.

The target/outlier audit identified negative or non-positive BER values, negative CO2 values, extreme high BER/CO2 values, extreme floor areas, future construction years, and implausible technical values.

Cleaning v2:

- Kept `TypeofRating == Existing`.
- Removed missing target values, though none were found at that step.
- Removed non-positive BER values.
- Removed negative CO2 values.
- Removed extreme target outliers.
- Removed invalid floor area and future construction records.
- Removed invalid assessment years.
- Set implausible technical predictor values to missing rather than dropping full rows.

Cleaned v2 final summary:

- Starting rows: 1,048,575
- Final cleaned rows: 824,395
- Percent retained: 78.620509%
- Columns: 245
- Assessment-year range: 2009-2026
- Post-scale-change records: 4,211 / 0.510799%
- Mean `berrating`: 229.2860
- Median `berrating`: 199.3200
- Mean `co2rating`: 52.6317
- Median `co2rating`: 43.9100

This cleaning is defensible because the dissertation focuses on high modelled energy/emissions priority. Rare edge cases such as negative CO2 or non-positive BER are documented and excluded from the main modelling sample because they are not central to identifying high technical-priority cases. Cleaning decisions are preserved in `cleaning_log_v2.csv`, `cleaning_rationale_v2.csv`, and `cleaning_v2_notes.md`.

## 7. Pre-EDA validation

Pre-EDA validation confirmed that cleaned v2 is internally consistent and ready for EDA:

- Feature inventory rows: 245
- Cleaned v2 columns: 245
- Unassigned cleaned columns: 0
- Duplicated feature-name rows: 0
- Low-leakage features: 11
- Medium-leakage features: 206
- High-leakage features: 28

High-leakage variables were identified before modelling. These include targets, rating outputs, and BER/DEAP output components such as `energyrating`, `berrating`, `co2rating`, `epc`, `cpc`, delivered-energy components, primary-energy components, and CO2 output components.

The source log was eventually fixed as a proper markdown file at `reports/notes/data_source_log.md`.

The 2026 records were retained but treated carefully because the BER display scale changed on 24 May 2026. The post-scale-change flag remains available, and 2026 is used as a sensitivity/holdout period rather than the main test set.

## 8. EDA findings

The main EDA finding is that BER and CO2 targets are right-skewed. The means are greater than the medians, with skewness recorded as 2.5160 for `berrating` and 3.4211 for `co2rating`. This supports ranking-oriented and top-risk screening metrics rather than relying on R2 alone.

Construction period patterns are strong and intuitive:

- `pre_1900`, `1900_1944`, and `1945_1978` have the highest mean BER and CO2 ratings.
- Newer groups such as `2012_2020` and `2021_plus` have much lower mean modelled BER ratings.
- This is not surprising, but it validates that the cleaned dataset reflects plausible building-stock mechanisms.

Heating-fuel patterns are also clear:

- Solid and peat fuels have the highest modelled CO2 ratings.
- Examples include Sod Peat, Peat Briquettes, Manufactured Smokeless Fuel, House Coal, and Solid Multi-Fuel.

Dwelling-type patterns required caution:

- Early EDA showed high mean BER/CO2 for categories such as Basement Dwelling, Apartment, House, and Top-floor apartment.
- Some categories are small or generic, so later stability checks added counts, medians, quartiles, and headline interpretation flags.

County patterns are descriptive only. They may reflect dwelling mix, fuel mix, age, floor area, assessment timing, and sample composition. They should not be interpreted as pure geographic effects.

The EDA is not the main contribution by itself. Its role is to validate mechanisms, identify caveats, and justify the modelling and priority-framework design.

## 9. Important EDA caveats and fixes

Small categories such as Basement Dwelling and generic Apartment should not be overinterpreted from means alone. Count and median support are required before making headline claims.

There were 68 records with `construction_age < 0`, equal to 0.008248% of cleaned v2. These are logically inconsistent because the recorded construction year is after the assessment year. They were excluded from the Model A modelling view as a conservative quality filter.

`ventilationmethod` was moved from the main Model A feature set to sensitivity-only. The reason is that it is closer to a BER/DEAP technical input than a simple observable screening feature.

## 10. Final Model A design

Model A tests whether low-information observable features can screen high modelled BER/CO2 cases.

Final main features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

Sensitivity-only features:

- `ventilationmethod`
- `year_of_construction`
- `construction_age`
- `floor_area_band`
- `assessment_year`
- `purposeofrating`

This design avoids target leakage, avoids detailed BER technical inputs, avoids redundant encodings, and aligns with a practical screening question: can a small set of transparent housing-stock features identify high modelled technical-priority cases?

## 11. Model A target hierarchy

Primary task:

- High-priority top-risk screening.

Primary binary/ranking targets:

- `high_ber_top_10_percent`
- `high_ber_top_20_percent`
- `high_co2_top_10_percent`
- `high_co2_top_20_percent`

Secondary task:

- Continuous regression for `berrating` and `co2rating`.

Thresholds were learned from the training set only and applied unchanged to validation, test, and 2026 holdout sets. Binary/ranking targets are primary because the dissertation is about prioritisation/screening. Regression metrics are secondary and support calibration and interpretation.

Training thresholds:

- `high_ber_top_10_percent`: 397.5480
- `high_ber_top_20_percent`: 310.6500
- `high_co2_top_10_percent`: 96.9300
- `high_co2_top_20_percent`: 72.8700

## 12. Temporal split

Model A uses temporal split Option B:

- Train: `assessment_year <= 2023`
- Validation: `assessment_year == 2024`
- Test: `assessment_year == 2025`
- Sensitivity holdout: `assessment_year == 2026`

Model A screening v1 split counts after excluding `construction_age < 0`:

- Train: 603,453
- Validation: 81,268
- Test: 93,165
- Sensitivity holdout: 46,441

This split is stricter and more realistic than a random split. The 2025 records form the main test set, while 2026 is kept as sensitivity/holdout because it contains post-24 May 2026 BER display-scale-change records.

## 13. Model A training results

Models trained:

- Classification: DummyClassifier, LogisticRegression, HistGradientBoostingClassifier.
- Regression: DummyRegressor, Ridge, HistGradientBoostingRegressor.

HistGradientBoostingClassifier was the best primary screening model across all four binary targets.

2025 test results:

| Target | ROC-AUC | recall@20 | lift@20 |
| --- | ---: | ---: | ---: |
| `high_ber_top_10_percent` | 0.9216 | 0.8246 | 4.1229 |
| `high_ber_top_20_percent` | 0.8982 | 0.6943 | 3.4714 |
| `high_co2_top_10_percent` | 0.9385 | 0.8924 | 4.4622 |
| `high_co2_top_20_percent` | 0.9140 | 0.7636 | 3.8178 |

These results support the main dissertation argument that low-information dwelling features can identify a large share of high modelled BER/CO2 cases.

## 14. Model A regression results

Regression is secondary. The best regression model was HistGradientBoostingRegressor, but performance was moderate rather than perfect.

2025 test R2:

- BER test R2: 0.3656
- CO2 test R2: 0.4255

This is methodologically useful. Model A is not a precise BER/CO2 calculator and is not trying to reconstruct the full BER/DEAP logic. It is more useful as a screening/prioritisation model than as an exact continuous predictor. This supports using top-risk recall and lift as the primary success criteria.

## 15. 2026 holdout sensitivity results

The 2026 holdout performance was stable and close to the 2025 test performance:

| Target | Holdout ROC-AUC | Holdout recall@20 | Holdout lift@20 |
| --- | ---: | ---: | ---: |
| `high_ber_top_10_percent` | 0.9254 | 0.8399 | 4.1993 |
| `high_ber_top_20_percent` | 0.8990 | 0.7040 | 3.5197 |
| `high_co2_top_10_percent` | 0.9390 | 0.8943 | 4.4713 |
| `high_co2_top_20_percent` | 0.9147 | 0.7753 | 3.8759 |

Keeping 2026 separate was methodologically correct because of the BER display-scale change. The model appears robust on this holdout.

## 16. SHAP explainability results

SHAP was run on the selected HistGradientBoostingClassifier Model A screening models. The main models explained were:

- `high_ber_top_20_percent`
- `high_co2_top_20_percent`

Top-10 models were also attempted as sensitivity:

- `high_ber_top_10_percent`
- `high_co2_top_10_percent`

Main BER top-20 SHAP ranking:

- `construction_period`: rank 1, mean |SHAP| 1.788943
- `mainwaterheatingfuel`: rank 2, mean |SHAP| 0.861948
- `dwellingtypedescr`: rank 3, mean |SHAP| 0.352262
- `mainspaceheatingfuel`: rank 4, mean |SHAP| 0.346840
- `groundfloorarea_sq_m`: rank 5, mean |SHAP| 0.342515

Main CO2 top-20 SHAP ranking:

- `construction_period`: rank 1, mean |SHAP| 1.707576
- `mainwaterheatingfuel`: rank 2, mean |SHAP| 0.822168
- `groundfloorarea_sq_m`: rank 3, mean |SHAP| 0.698372
- `mainspaceheatingfuel`: rank 4, mean |SHAP| 0.424385
- `dwellingtypedescr`: rank 5, mean |SHAP| 0.353760

Interpretation:

- Construction period dominates both models.
- Heating-fuel variables are important, especially for CO2.
- Floor area is more important in the CO2 model than in the BER model.
- SHAP confirms that the model is relying on interpretable housing-stock features, not hidden high-leakage BER outputs.

Caution:

- SHAP explains model predictions, not causal effects.
- Categorical variables are ordinal encoded, so category-level directional interpretation should be cautious.
- Global importance rankings are safer than precise marginal-effect claims.

## 17. Current dissertation narrative

The dissertation now argues that cleaned BER data can support a transparent technical screening framework for Irish residential retrofit prioritisation. EDA confirms expected building-stock mechanisms: older dwellings and solid/peat heating fuels are associated with higher modelled BER/CO2 outcomes. Model A then shows that a restricted set of six low-information features can identify a large share of high modelled energy and emissions cases.

SHAP shows that the model's rankings are driven by interpretable dwelling characteristics, especially construction period, heating-fuel variables, floor area, and dwelling type. The next step is to translate the cleaned BER and CO2 outputs into a transparent technical priority score.

The dissertation contribution is not that the model predicts actual energy use or optimal retrofit spending. The contribution is a reproducible BER-based evidence pipeline: validation, cleaning, EDA, restricted screening, explainability, and transparent technical prioritisation.

## 18. What has been completed

- [x] Topic selected and narrowed.
- [x] Key literature identified.
- [x] Data source logged.
- [x] Raw SEAI BER file audited.
- [x] Canonical all-column parquet created.
- [x] Cleaned v2 dataset created.
- [x] Feature inventory and leakage audit completed.
- [x] EDA v2 completed.
- [x] Model A feature design completed.
- [x] Pre-training patch completed.
- [x] Model A screening models trained.
- [x] Model A primary results reviewed.
- [x] SHAP explainability completed.
- [ ] Technical priority score.
- [ ] Optional lightweight Model B benchmark.
- [ ] Sensitivity checks.
- [ ] Results chapter drafting.
- [ ] Discussion and limitations.
- [ ] Final dissertation write-up.

## 19. What remains to be done

Core remaining:

1. Technical priority score.
2. Priority-score sensitivity checks.
3. Results narrative.
4. Discussion and limitations.
5. Final dissertation write-up.

Optional:

1. Lightweight Model B benchmark ceiling.
2. Simple descriptive archetype/clustering extension.
3. Additional cost/equity overlays only if real supporting data is added.

## 20. Risks and limitations to remember

- BER and CO2 are modelled asset-performance outputs, not measured household energy use.
- There is no real retrofit cost data in the current core dataset.
- There is no equity, fuel-poverty, household-income, deprivation, or vulnerability data in the current core dataset.
- BER records are not a complete random sample of all Irish dwellings.
- The 2026 BER display-scale change is handled as sensitivity/holdout.
- Target leakage risk is managed through restricted Model A.
- SHAP is not causal.
- Missing category treatment should be documented.
- County-level findings are descriptive and may reflect dwelling mix.
- Optional Model B, if attempted, should be framed as a lightweight benchmark ceiling rather than the main dissertation argument.

## 21. Immediate next decision

The immediate next step is to create the BER-based technical priority score. This score should use observed cleaned BER and CO2 outputs, not Model A predictions. Model A supports the screening and explainability argument; the score itself should be transparent and auditable.

The score should stay within the current scope: technical BER-based prioritisation. It should not include assumed retrofit costs, EUR/tCO2 avoided, household income, deprivation, or equity weighting unless those datasets are explicitly added later.

## 22. Review questions for me

- Am I comfortable with the narrowed scope?
- Does the research question still match the analysis?
- Is the project contribution clear enough?
- Are the Model A results strong enough for the dissertation?
- Am I comfortable using SHAP as model explanation rather than causality?
- Should Model B remain optional, or should I run it as a lightweight benchmark?
- Am I ready to move to the technical priority score?
- Is there anything here that my supervisor would likely challenge?
