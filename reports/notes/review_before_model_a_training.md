# Review Before Model A Training

## 1. Current dissertation scope

The dissertation has been narrowed to a focused BER-based technical prioritisation project.

Core scope:

- SEAI BER data validation and cleaning.
- EDA of cleaned existing dwellings.
- Model A restricted low-information screening model.
- SHAP explainability for Model A.
- Transparent BER-based technical priority score.
- Simple sensitivity checks.

The project does not claim:

- actual household energy use,
- actual retrofit savings,
- cost-effectiveness,
- equity impacts,

unless supporting datasets are added later.

## 2. Current research question

Which dwelling characteristics best explain high modelled residential energy demand and CO2 emissions in Ireland, and can low-information BER features support transparent technical retrofit prioritisation?

## 3. Core academic papers and how they shape the project

1. **Which homes, where first? (2026)**

- Used as the broad methodological blueprint for EPC/BER data, explainable ML, prioritisation and decision support.
- Adapted carefully so this project avoids tautological BER-input prediction.
- Supports the decision-support framing, but the MSc dissertation now focuses on Model A rather than the full broader framework.

2. **Raushan et al. (2024)**

- Used to justify treating BER data validation, cleaning logs, data lineage and quality checks as formal methodology stages.
- Supports documenting exclusions, missingness, quality flags and reproducible derived datasets before modelling.

3. **Coyne & Denny (2021)**

- Used as the conceptual guardrail.
- BER is modelled asset performance, not actual household energy use.
- The project avoids claiming real-world savings or measured household energy behaviour.

## 4. Data pipeline and file architecture

**Raw Excel:** `data/raw/BERPublicsearch (DATASET).xlsx`

- Source of record.
- Preserved unchanged.
- One sheet: `BERPublicsearch`.
- 1,048,575 raw data rows and 211 raw columns.

**Canonical parquet:** `data/interim/ber_canonical_all_columns.parquet`

- Full derived copy of all 211 original SEAI columns plus helper fields.
- Created to avoid being locked into a narrow early extract.
- Used as the safety-net extract for rebuilding cleaned datasets or later feature checks.

**Cleaned v2:** `data/processed/ber_clean_existing_v2.parquet`

- Main working dataset from now on.
- Used for EDA, Model A, SHAP, priority score and sensitivity checks.

Cleaning v1 is superseded and should be treated only as a pilot/proof-of-process cleaning run.

## 5. Cleaned v2 dataset summary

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

`berrating` and `co2rating` are modelled BER/DEAP asset-performance outputs. They are not measured household energy use.

## 6. Cleaning decisions

Cleaning v2:

- kept Existing ratings only,
- removed missing targets,
- removed non-positive `BerRating`,
- removed negative `CO2Rating`,
- removed extreme high `BerRating > 1500`,
- removed extreme high `CO2Rating > 500`,
- removed floor area above 1,000 sq m,
- removed future construction years,
- removed invalid assessment years,
- set implausible U-values and extreme heating/water-heating efficiency values to missing rather than removing whole rows.

Non-positive BER and negative CO2 values may reflect rare high-renewable/export cases or DEAP artefacts. They were excluded from the main retrofit-need modelling sample because they are rare edge cases and not central to identifying high modelled energy/emissions priority.

## 7. EDA v2 findings

**Target distributions**

- `berrating` and `co2rating` are right-skewed.
- Mean is greater than median for both targets.
- `berrating` skewness is 2.5160 and `co2rating` skewness is 3.4211.
- Ranking metrics and top-risk recall may be more useful than R2 alone.

**Dwelling type**

- Highest mean `berrating`: Basement Dwelling, Apartment, House, Top-floor apartment, Ground-floor apartment.
- Highest mean `co2rating`: Apartment, House, Basement Dwelling, Detached house, End of terrace house.

**Construction period**

- Older dwellings have much higher mean `berrating` and `co2rating`.
- Highest groups are `pre_1900`, `1900_1944` and `1945_1978`.
- This is intuitive but useful mechanism validation.

**Heating fuel**

- Solid/peat fuels show the highest mean `co2rating`.
- Highest categories include Sod Peat, Peat Briquettes, Manufactured Smokeless Fuel, House Coal and Solid Multi-Fuel.

**County**

- County patterns are descriptive only.
- County comparisons may reflect dwelling mix, heating fuel, construction age, floor area, assessment timing and sample composition.

## 8. Why the intuitive findings still matter

The finding that older dwellings have worse modelled performance is intuitive, but the dissertation contribution is not simply that older homes are worse. The contribution is to quantify these patterns at national scale, test whether low-information features can screen for high-priority technical cases, explain the screening model, and convert the results into a transparent BER-based technical priority framework.

## 9. Target-leakage correction

`BerRating` and `CO2Rating` are calculated BER/DEAP outputs. Using detailed BER inputs such as U-values, system efficiencies, delivered-energy components, primary-energy components or CO2 components to predict them would risk reconstructing the BER calculator.

Therefore:

- Model A uses restricted low-information features.
- High-leakage variables are excluded as predictors.
- Model B/full technical modelling is optional or explanatory only, not core.

## 10. Final Model A feature set

Main Model A features:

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

Redundant encodings are not used together in the main model:

- Do not use `construction_period`, `year_of_construction` and `construction_age` together in the main model.
- Do not use `groundfloorarea_sq_m` and `floor_area_band` together in the main model.

## 11. Target strategy for Model A

Primary top-risk/ranking targets to be created during modelling using training thresholds only:

- `high_ber_top_10_percent`
- `high_ber_top_20_percent`
- `high_co2_top_10_percent`
- `high_co2_top_20_percent`

Secondary continuous targets:

- `berrating`
- `co2rating`

Thresholds must be derived from training data only to avoid leakage.

## 12. Temporal split

Use Option B:

- Train: `assessment_year <= 2023`
- Validation: `assessment_year == 2024`
- Test: `assessment_year == 2025`
- Sensitivity holdout: `assessment_year == 2026`

Row counts:

- Train: 603,503
- Validation: 81,286
- Test: 93,165
- Sensitivity holdout: 46,441

2026 is kept as sensitivity/holdout because it contains the post-24 May 2026 BER display-scale-change records.

## 13. Model A success criteria

Model A should not be judged mainly by whether it matches a full technical BER-input model's R2. Its purpose is screening.

Primary future metrics:

- top-decile recall for highest `berrating` dwellings,
- top-quintile recall for highest `berrating` dwellings,
- top-decile recall for highest `co2rating` dwellings,
- top-quintile recall for highest `co2rating` dwellings,
- precision in top-risk decile,
- lift versus random targeting,
- ROC-AUC for top-quartile high-energy classification,
- ROC-AUC for top-quartile high-CO2 classification.

Secondary metrics:

- MAE
- RMSE
- R2

If Model A has modest R2 but strong top-risk recall/lift, it can still be successful as a screening model.

## 14. Construction age quality check

- `construction_age < 0` records: 68
- Missing `construction_age` records: 0

This does not block the main Model A because `construction_age` is sensitivity-only. If a sensitivity model uses `construction_age`, these cases must be handled.

## 15. What is ready now

- Cleaned v2 dataset is ready.
- EDA v2 is complete.
- Model A feature set is finalised.
- Target strategy is documented.
- Temporal split is documented.
- High-leakage predictors are excluded.
- Modelling readiness status is ready.

## Final pre-training patch

The pre-training patch in `src/09_model_a_pretraining_patch_v1.py` has been applied.

- Data source log fixed: `reports/notes/data_source_log.md` is a proper markdown file.
- Ventilation moved to sensitivity-only: `ventilationmethod` is no longer a main Model A feature because it is a BER/DEAP input and may be closer to technical assessment than simple observable screening data.
- Primary task clarified: Model A is primarily a top-risk binary/ranking screening model.
- Continuous regression made secondary: `berrating` and `co2rating` regression supports interpretation and calibration, but the main dissertation value is screening high-priority technical cases.
- Dwelling-type findings require count and median support before interpretation, especially for surprising or generic categories such as Basement Dwelling, Apartment and House.
- `construction_age < 0` records documented: 68 records, equal to 0.008248% of the cleaned dataset.
- Lightweight Model B benchmark retained as optional ceiling, not a full core dissertation chapter.

Revised main Model A features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

Revised sensitivity-only features:

- `ventilationmethod`
- `year_of_construction`
- `construction_age`
- `floor_area_band`
- `assessment_year`
- `purposeofrating`

## 16. Remaining cautions before training

- Ensure no high-leakage variables enter Model A.
- Create top-risk thresholds from training data only.
- Use 2025 as final test, not validation.
- Keep 2026 separate as sensitivity/holdout.
- Treat BER/CO2 as modelled asset-performance outputs.
- Do not claim cost/equity/actual savings.
- Handle missing main heating and water heating values consistently, likely as explicit `Missing` categories.
- If `ventilationmethod` is used in sensitivity checks, encode missing values consistently and keep it separate from the main Model A specification.

## 17. Next step

Next script:

`src/09_model_a_screening_v1.py`

It should:

- train baseline and tree-based restricted screening models,
- evaluate continuous metrics as secondary,
- evaluate top-risk screening metrics as primary,
- save model results tables,
- avoid SHAP until the next explainability step.

## 18. Review checklist

- [ ] Am I comfortable with the narrowed scope?
- [ ] Is the final research question clear?
- [ ] Is the data pipeline clear?
- [ ] Is v2 clearly the main working dataset?
- [ ] Are cost/equity assumptions removed?
- [ ] Are high-leakage features excluded from Model A?
- [ ] Is the temporal split acceptable?
- [ ] Are Model A success metrics clear?
- [ ] Are the intuitive EDA findings framed as mechanism validation rather than the main contribution?
- [ ] Is the project ready for Model A training?
