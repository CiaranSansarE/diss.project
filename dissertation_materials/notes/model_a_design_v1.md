# Model A Design V1

## Dataset used

Model A design uses `data/processed/ber_clean_existing_v2.parquet`.

- Rows: 824,395
- Columns: 245

## Why Model A exists

Model A is the restricted low-information screening model for the focused MSc dissertation. It tests whether readily observable BER features can screen for dwellings with high modelled BER/DEAP energy demand and CO2 ratings.

The model does not predict actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

## Why the feature set is restricted

The main feature set avoids detailed BER technical inputs and direct BER/DEAP outputs. This keeps Model A aligned with a practical screening question: can low-information dwelling characteristics identify high modelled technical priority cases?

The main model also avoids redundant encodings. It does not use `construction_period`, `year_of_construction`, and `construction_age` together, and it does not use both `groundfloorarea_sq_m` and `floor_area_band` together.

## Why this avoids target leakage

`berrating` and `co2rating` are modelled BER/DEAP outputs. Variables such as `energyrating`, `epc`, `cpc`, delivered-energy components, primary-energy components, CO2 components, U-values, and system efficiencies are excluded from the main Model A predictor set because they either are targets/outputs or detailed technical inputs close to the BER calculation.

## Why old-home findings are intuitive but useful

EDA showed that older construction periods have higher mean modelled BER and CO2 ratings. This is intuitive, but it is still useful mechanism validation: it confirms the cleaned dataset reflects expected building-stock patterns before modelling, and it helps justify construction period as a transparent low-information feature.

## Final main feature set

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

## Sensitivity features

- `ventilationmethod`
- `year_of_construction`
- `construction_age`
- `floor_area_band`
- `assessment_year`
- `purposeofrating`

Sensitivity features are available for robustness checks but are not part of the primary Model A specification. `ventilationmethod` is sensitivity-only because it is a BER/DEAP input and may be closer to technical assessment than simple observable screening data.

## Target strategy

Primary binary/ranking screening targets to be created during modelling using training-data thresholds only:

- `high_ber_top_10_percent`
- `high_ber_top_20_percent`
- `high_co2_top_10_percent`
- `high_co2_top_20_percent`

Secondary continuous targets:

- `berrating`
- `co2rating`

Binary/ranking targets should be created during modelling using training-data thresholds only. They are not added to the cleaned v2 dataset in this design step. Continuous regression supports interpretation and calibration, but top-risk screening is the primary Model A task.

## Temporal split

Model A uses temporal split Option B:

- train: 603,503 rows (73.21%), assessment_year <= 2023
- validation: 81,286 rows (9.86%), assessment_year == 2024
- test: 93,165 rows (11.30%), assessment_year == 2025
- sensitivity_holdout: 46,441 rows (5.63%), assessment_year == 2026

The 2026 records are kept as a sensitivity holdout because they contain all post-24 May 2026 BER display-scale-change records.

## Success criteria

Model A is not judged primarily by matching the full BER technical model's R2. Its purpose is to test whether low-information features can screen for high-priority technical cases.

Primary future metrics:

- top-decile recall for highest `berrating`
- top-quintile recall for highest `berrating`
- top-decile recall for highest `co2rating`
- top-quintile recall for highest `co2rating`
- precision in top-risk decile
- lift versus random targeting
- ROC-AUC for top-quartile high-energy classification
- ROC-AUC for top-quartile high-CO2 classification

Secondary metrics:

- MAE
- RMSE
- R2

## Construction age quality check

- `construction_age < 0` records: 68
- Missing `construction_age` records: 0

Negative construction ages appear where the recorded year of construction is after the assessment year. These records are documented in `outputs/tables/model_a_construction_age_quality_check_v1.csv`.

Because `construction_age` is sensitivity-only, these cases do not block the primary Model A specification. They should be handled carefully if the sensitivity model uses `construction_age`.

## Modelling readiness

Overall readiness status: **ready**

Readiness details are saved to `outputs/tables/model_a_modelling_readiness_check_v1.csv`.

## Next step

The next step is to train Model A baseline and tree-based screening models. The first modelling script should create transparent baseline models and tree-based candidates, evaluate top-risk screening performance, and keep SHAP for the following explainability step.

## Pre-training patch v1

The pre-training patch in `src/09_model_a_pretraining_patch_v1.py` revises the active Model A design before training.

### Revised main feature set v2

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

### Revised sensitivity-only features

- `ventilationmethod`
- `year_of_construction`
- `construction_age`
- `floor_area_band`
- `assessment_year`
- `purposeofrating`

`ventilationmethod` is moved to sensitivity-only because it is a BER/DEAP input and may be closer to technical assessment than simple observable screening data.

### Primary task hierarchy

Model A is primarily a binary/ranking screening model for high-priority technical cases:

- `high_ber_top_10_percent`
- `high_ber_top_20_percent`
- `high_co2_top_10_percent`
- `high_co2_top_20_percent`

Continuous regression for `berrating` and `co2rating` is secondary. It supports interpretation and calibration, but the dissertation's main Model A value is screening high-priority technical cases.

### Dwelling-type stability checks

Dwelling-type EDA findings should be interpreted with count and median support. Small or generic categories such as Basement Dwelling, Apartment or House should not be overinterpreted from mean rankings alone.

The stability table is saved to `outputs/tables/pretraining_dwelling_type_stability_check_v1.csv`.

### Construction-age issue

There are 68 records where `construction_age < 0`, equal to 0.008248% of cleaned v2. This is logically inconsistent and may indicate date or data-entry issues.

Because `construction_age` is sensitivity-only, these records do not block the main Model A. If `construction_age` is used in a sensitivity model, either exclude these records from that modelling view or explicitly handle them as a quality filter.

### Model B benchmark ceiling

Model B is retained only as an optional/lightweight benchmark ceiling after Model A. It is not the core dissertation model and should not be overclaimed as independent discovery of actual energy behaviour.
