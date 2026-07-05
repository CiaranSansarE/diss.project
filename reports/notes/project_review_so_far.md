# Project Review So Far

## 1. Dissertation aim

This dissertation uses the SEAI BER Research Tool dataset to build a focused, explainable BER-based technical retrofit-prioritisation framework for Irish residential dwellings.

The aim is not simply to predict BER class. The project is framed as a focused decision-support workflow that uses cleaned BER asset-performance data to understand high modelled residential energy demand and CO2 emissions, build a restricted low-information screening model, explain that model with SHAP, and support a transparent BER-based technical priority score.

The work completed so far has focused on safe data access, full-data extraction, audit, profiling, outlier review, cleaning, data-lineage documentation, pre-EDA validation, EDA v2, and methodology/scope correction. No machine learning model has been built yet.

## 2. Research question

Which dwelling characteristics best explain high modelled residential energy demand and CO₂ emissions in Ireland, and can low-information BER features support transparent technical retrofit prioritisation?

## Focused dissertation scope

The core project is now a BER-based technical prioritisation dissertation. It uses the cleaned SEAI BER v2 dataset to describe modelled energy/CO2 patterns, build a restricted screening model, explain that model with SHAP, and create a transparent technical priority score. It does not claim actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

## Core vs optional components

Core:

- data validation and cleaning,
- EDA v2,
- restricted screening model / Model A,
- SHAP on Model A,
- BER-based technical priority score,
- simple sensitivity checks.

Optional/stretch:

- full technical Model B,
- clustering/archetypes,
- cost/equity overlays,
- marginal abatement cost curves,
- dashboard.

The full technical explanatory model and clustering may still be attempted after the core dissertation is complete, but they are no longer required for the main dissertation argument.

## Scope correction: no unsupported cost/equity assumptions

The current v2 dataset contains BER asset-performance data but does not contain real retrofit cost, household income, deprivation, fuel poverty, or social-equity variables.

Therefore, the core dissertation will not claim cost-effective or equitable prioritisation. Cost and equity may be mentioned only as future research or optional later extensions if suitable datasets are added.

The current priority score will be a BER-based technical priority score, not a cost-effectiveness or equity score.

Future extensions could add:

- SEAI retrofit cost or grant assumptions,
- CSO SAPS or deprivation indicators,
- fuel-poverty or household vulnerability data.

## 3. Core papers guiding the project

The project is guided by three core papers.

- **Which homes, where first? (2026)**: methodological inspiration for EPC data, machine learning, SHAP, clustering, and prioritisation, adapted here into a narrower MSc scope focused on Model A and a BER-based technical priority score.
- **Raushan et al. (2024)**: Irish BER/EPC data validation and cleaning anchor.
- **Coyne & Denny (2021)**: conceptual guardrail showing that BER/EPC asset ratings do not equal actual household energy use.

Together, these papers shaped the project in four main ways:

- Data validation is treated as a formal stage before modelling.
- BER outcomes are interpreted as modelled asset-performance indicators, not actual metered household energy use.
- The dissertation avoids overclaiming actual household energy savings from BER-based modelling.
- ML, SHAP, and transparent technical prioritisation provide the core decision-support structure. Clustering remains optional/stretch.

This framing keeps the project useful for retrofit prioritisation while staying careful about what BER data can and cannot prove.

## 4. Data architecture

The current pipeline has three main data layers.

**Raw Excel**

`data/raw/BERPublicsearch (DATASET).xlsx`

- Untouched source of record.
- Around 842.8 MiB.
- One sheet: `BERPublicsearch`.
- 1,048,575 non-empty data rows.
- 211 raw columns.

**Canonical parquet**

`data/interim/ber_canonical_all_columns.parquet`

- Full derived analysis copy.
- Preserves all 211 original SEAI columns plus 5 helper fields.
- Used as the safety net if the cleaned dataset needs to be rebuilt.
- Avoids repeatedly streaming the very large Excel workbook.

**Cleaned v2**

`data/processed/ber_clean_existing_v2.parquet`

- Main working dataset from now on.
- Built from the canonical all-column parquet.
- Used for EDA v2, Model A, SHAP, technical priority scoring, and simple sensitivity checks.

Cleaning v1 is superseded. It was a useful pilot/proof-of-process cleaning run created from a narrow selected extract. Cleaning v2 replaces v1 because v2 was rebuilt from the full canonical parquet and carries forward the wider feature universe needed for later EDA, Model A, SHAP, technical priority scoring, and sensitivity checks.

## 5. Canonical extract summary

The canonical extract was created from the raw Excel workbook using `openpyxl` in read-only streaming mode and written to parquet.

| Item | Value |
| --- | ---: |
| Rows written | 1,048,575 |
| Raw columns preserved | 211 |
| Output columns | 216 |

The five helper fields added to the canonical extract are:

- `DateOfAssessment_raw`
- `DateOfAssessment_parsed`
- `assessment_year`
- `flag_assessment_year_invalid`
- `flag_after_ber_scale_change`

The canonical extract was created to:

- avoid re-streaming the huge Excel workbook for every later analysis stage,
- prevent the project from being locked into the earlier narrow selected extract,
- support the restricted screening model and optional later technical extensions,
- preserve clear data lineage from raw source to derived analysis copy to cleaned dataset.

The raw workbook remains unchanged.

## 6. Cleaned v2 summary

`data/processed/ber_clean_existing_v2.parquet` is the main working dataset.

| Metric | Value |
| --- | ---: |
| Starting rows | 1,048,575 |
| Final cleaned rows | 824,395 |
| Percent retained | 78.620509% |
| Column count | 245 |
| Assessment year range | 2009-2026 |
| Post-BER scale-change records | 4,211 |
| Post-BER scale-change percent | 0.510799% |
| Median `berrating` | 199.32 |
| Mean `berrating` | 229.2860 |
| Median `co2rating` | 43.91 |
| Mean `co2rating` | 52.6317 |
| Median `groundfloorarea_sq_m` | 102.88 |
| Mean `groundfloorarea_sq_m` | 120.1033 |

The main targets are `berrating` and `co2rating`. The secondary descriptive target is `energyrating`.

## 7. Cleaning rules applied

Cleaning v2 applied the following rules in sequence:

| Rule type | Rule | Reason |
| --- | --- | --- |
| Scope exclusion | Keep `TypeofRating == Existing` | Focuses the project on existing residential dwellings, which are the relevant stock for retrofit prioritisation. |
| Target exclusion | Remove missing `BerRating` or `CO2Rating` | Main target-driven analysis requires valid energy and emissions target values. |
| Target exclusion | Remove `BerRating <= 0` | Excludes rare edge cases that are not central to high energy-demand retrofit prioritisation. |
| Target exclusion | Remove `CO2Rating < 0` | Excludes rare edge cases that are not central to high emissions retrofit prioritisation. |
| Outlier exclusion | Remove `BerRating > 1500` | Prevents extreme target values from distorting EDA and model training. |
| Outlier exclusion | Remove `CO2Rating > 500` | Prevents extreme emissions values from distorting EDA and model training. |
| Predictor validity | Remove non-positive floor area | Floor area must be positive for meaningful dwelling-size interpretation. |
| Outlier exclusion | Remove `GroundFloorArea(sq m) > 1000` | Excludes extremely large records unlikely to represent ordinary domestic dwellings in the main sample. |
| Date validity | Remove `Year_of_Construction > 2026` | Future construction years are invalid for the project timeline. |
| Date validity | Remove invalid assessment years | Assessment dates are needed for temporal analysis, `assessment_year`, and `construction_age`. |
| Predictor sanitation | Set implausible U-values to missing | Preserves otherwise usable rows while preventing suspect predictor values from influencing downstream models. |
| Predictor sanitation | Set extreme heating/water-heating efficiencies above 1000 to missing | Treats extreme system-efficiency values as predictor-quality issues rather than row-level target-validity failures. |

Non-positive `BerRating` and negative `CO2Rating` values may represent rare high-renewable/export cases or DEAP artefacts. They were excluded from the main retrofit-need modelling sample because they are rare edge cases and not central to identifying high energy/emissions retrofit priority.

Some values were set to missing rather than causing row removal because the affected fields are predictors, not the main targets. This keeps valid BER/CO2 records in the dataset while protecting downstream analysis from implausible technical inputs. Heating efficiency values above 100 were not automatically removed because BER efficiency fields may reflect adjustment conventions or high-efficiency systems; only extreme values above 1000 were set to missing in v2.

## 8. Methodology correction before EDA

A key methodology correction was made before EDA and modelling.

`BerRating` and `CO2Rating` are calculated BER/DEAP outputs. If detailed BER technical inputs such as U-values, efficiencies, delivered-energy components, primary-energy components, or other component outputs are used to predict them, a model may largely reconstruct the BER calculation. This creates a target-leakage or tautology risk.

The revised modelling strategy prioritises one core modelling role and keeps the broader technical model as optional/stretch.

**Model A: Restricted screening model**

- Uses low-information, policy-observable features only.
- Example features: county, dwelling type, construction period, floor area, heating fuel, water-heating fuel, ventilation method, and assessment year.
- Purpose: test whether high-energy/high-emission dwellings can be identified using readily observable features.

**Model B: Full technical explanatory model**

- May use detailed BER technical variables.
- Purpose: explain modelled BER/CO2 drivers.
- Not presented as independent prediction of real-world household energy use.
- High performance is expected and should not be overclaimed because many inputs are close to the BER calculation process.
- Optional/stretch only, no longer required for the main dissertation argument.

This correction keeps the project analytically useful while avoiding inflated claims from predicting calculated BER outcomes with their own technical inputs.

## 9. Priority-score correction

For dwellings already in the BER dataset, the transparent BER-based technical priority score should mainly use observed cleaned `berrating` and `co2rating`, not predicted values.

Machine learning supports:

- explanation,
- low-information screening,
- sensitivity testing.

The score may use:

- observed `berrating`,
- observed `co2rating`,
- dwelling type,
- construction period,
- floor area,
- main space-heating fuel,
- `uncertainty_penalty`,
- `flag_after_ber_scale_change` for sensitivity.

The score should not use:

- assumed retrofit costs,
- EUR per tonne CO2 avoided,
- household income,
- deprivation,
- equity weighting,

unless those datasets are explicitly added later.

Predicted values may still be useful in a low-information screening setting, especially where detailed BER records are unavailable, but they should not replace observed cleaned BER/CO2 values for certified dwellings.

## 10. Feature-group inventory

`outputs/tables/feature_group_inventory_v2.csv` now separates variables into groups for downstream analysis.

It distinguishes:

- targets,
- restricted screening features,
- full technical explanatory features,
- high-leakage variables,
- priority-score features.

Examples of lower-leakage features include:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`

Examples of medium-leakage or technical features include:

- U-values,
- efficiencies,
- geometry fields,
- ventilation and fabric fields.

High-leakage variables that should be excluded as predictors include:

- `energyrating`
- `berrating`
- `co2rating`
- `epc`
- `cpc`
- `totalprimaryenergyfact`
- `totalco2emissions`
- delivered-energy components,
- primary-energy components,
- CO2 component outputs.

This inventory will help keep EDA, restricted modelling, optional full technical modelling, optional clustering, and technical priority scoring analytically distinct.

## 11. Temporal split decision

Descriptive EDA may use the full cleaned v2 dataset.

Modelling feature selection and model development should use training/validation data only. Final model performance should be evaluated on an untouched test set.

The proposed split is:

- Train: `assessment_year <= 2023`
- Validation: `assessment_year == 2024`
- Test: `assessment_year >= 2025`

EDA v2 should produce temporal split counts to verify whether this split gives workable sample sizes and whether any sensitivity checks are needed.

## 12. BER 2026 scale-change issue

The BER display scale changed on 24 May 2026.

Cleaned v2 contains 4,211 records after this scale-change date, equal to about 0.510799% of the cleaned data.

These records are kept in v2 but flagged using `flag_after_ber_scale_change`. Later modelling and sensitivity analysis should test whether excluding these records changes the results.

Because the affected records are a small share of the cleaned dataset, keeping and flagging them is a defensible v2 position before EDA. The issue should remain visible in the dissertation methodology and sensitivity-check plan.

## 13. Files created so far

### `data/raw`

- `BERPublicsearch (DATASET).xlsx`

### `data/interim`

- `ber_canonical_all_columns.parquet`
- `ber_canonical_preview_1000.csv`
- `ber_sample_1000.csv`
- `ber_sample_10000.csv`
- `ber_selected_audit.parquet`
- `ber_selected_audit_sample_50000.csv`

### `data/processed`

- `ber_clean_existing_v1.parquet`
- `ber_clean_existing_v1_sample_50000.csv`
- `ber_clean_existing_v2.parquet`
- `ber_clean_existing_v2_sample_50000.csv`

### `outputs/tables`

- `column_inventory.csv`
- `data_types_sample.csv`
- `missingness_sample.csv`
- `full_missingness_summary.csv`
- `key_numeric_summary.csv`
- `key_category_counts.csv`
- `target_variable_summary.csv`
- `target_quantile_summary.csv`
- `outlier_rule_counts.csv`
- `extreme_records_ber_high.csv`
- `extreme_records_ber_low.csv`
- `extreme_records_co2_high.csv`
- `extreme_records_co2_low.csv`
- `extreme_records_floor_area_high.csv`
- `extreme_records_future_years.csv`
- `canonical_column_mapping.csv`
- `canonical_completeness_summary.csv`
- `column_name_mapping_v1.csv`
- `column_name_mapping_v2.csv`
- `cleaning_log_v1.csv`
- `cleaning_log_v2.csv`
- `cleaning_rationale_v1.csv`
- `cleaning_rationale_v2.csv`
- `clean_sample_summary_v1.csv`
- `clean_sample_summary_v2.csv`
- `clean_energy_rating_counts_v1.csv`
- `clean_energy_rating_counts_v2.csv`
- `clean_dwelling_type_counts_v1.csv`
- `clean_dwelling_type_counts_v2.csv`
- `clean_heating_fuel_counts_v1.csv`
- `clean_heating_fuel_counts_v2.csv`
- `feature_group_inventory_v2.csv`
- EDA v2 tables beginning `eda_`

### `reports/notes`

- `data_source_log.md`
- `data_audit_notes.md`
- `full_profile_notes.md`
- `target_outlier_audit_notes.md`
- `canonical_extract_notes.md`
- `cleaning_v1_notes.md`
- `cleaning_v2_notes.md`
- `project_review_so_far.md`
- `key_papers_decision_log.md`
- `methodology_decision_log.md`
- `methodology_correction_log_v1.md`
- `pre_eda_validation_v2_notes.md`
- `eda_v2_notes.md`
- `review_before_eda_v2.md`

### `src`

- `audit_ber_excel.py`
- `profile_ber_full.py`
- `02_target_outlier_audit.py`
- `03_create_clean_dataset_v1.py`
- `04_create_canonical_parquet.py`
- `05_create_clean_dataset_v2_from_canonical.py`
- `06_pre_eda_validation_v2.py`
- `07_eda_v2.py`

### `notebooks`

- `01_data_audit.ipynb`

## 14. Current status

The project has completed data architecture, canonical extraction, cleaning v2, cleaning rationale documentation, pre-EDA validation, EDA v2, and methodology/scope correction.

The current main working dataset is:

`data/processed/ber_clean_existing_v2.parquet`

The project is now focused on the core MSc pathway: Model A, SHAP on Model A, a BER-based technical priority score, and simple sensitivity checks.

## 15. Next planned step

EDA v2 uses:

`data/processed/ber_clean_existing_v2.parquet`

After EDA, the next core stages are:

- finalise the Model A feature set,
- build Model A,
- evaluate top-risk screening performance,
- run SHAP on Model A,
- create the BER-based technical priority score,
- run simple sensitivity checks.
