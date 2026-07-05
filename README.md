# BER Retrofit Prioritisation

## Current Project Status

**Project aim:** This MSc Business Analytics dissertation asks: *Which Irish homes should be retrofitted first?* The project uses the SEAI BER Research Tool / National BER Dataset to develop a focused explainable retrofit-prioritisation framework for Irish residential dwellings. The current research question is: *Which dwelling characteristics best explain high modelled residential energy demand and CO₂ emissions in Ireland, and can low-information BER features support transparent technical retrofit prioritisation?* The methodology is framed around modelled BER asset-performance outcomes, a restricted low-information screening model, SHAP explainability for Model A, and a transparent BER-based technical priority score.

## Focused Dissertation Scope

The core project is now a BER-based technical prioritisation dissertation. It uses the cleaned SEAI BER v2 dataset to describe modelled energy/CO2 patterns, build a restricted screening model, explain that model with SHAP, and create a transparent technical priority score. It does not claim actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

## Core vs Optional Components

Core components are data validation and cleaning, EDA v2, restricted screening model / Model A, SHAP on Model A, BER-based technical priority score, and simple sensitivity checks.

Optional/stretch components are full technical Model B, clustering/archetypes, cost/equity overlays, marginal abatement cost curves, and a dashboard. The full technical explanatory model and clustering may still be attempted after the core dissertation is complete, but they are no longer required for the main dissertation argument.

**Scope correction: no unsupported cost/equity assumptions:** The cleaned v2 dataset contains BER asset-performance data but does not contain real retrofit cost, household income, deprivation, fuel poverty, or social-equity variables. The core dissertation will therefore not claim cost-effective or equitable prioritisation. Cost and equity may be mentioned only as future extensions if suitable datasets are added, such as SEAI retrofit cost/grant assumptions, CSO SAPS/deprivation indicators, or fuel-poverty and household vulnerability data.

**Priority-score scope:** The current score will be a transparent BER-based technical priority score. It may use observed cleaned `berrating`, observed cleaned `co2rating`, dwelling type, construction period, floor area, main space-heating fuel, `uncertainty_penalty`, and `flag_after_ber_scale_change` for sensitivity. It should not use assumed retrofit costs, EUR per tonne CO2 avoided, household income, deprivation, or equity weighting unless those datasets are explicitly added later.

**Final pre-training patch:** `src/09_model_a_pretraining_patch_v1.py` moves `ventilationmethod` from main Model A features to sensitivity-only, makes top-risk binary/ranking screening the primary Model A task, keeps continuous regression secondary, documents the 68 negative `construction_age` records, and retains Model B only as an optional lightweight benchmark ceiling.

**Raw dataset:** The raw Excel workbook is preserved unchanged at `data/raw/BERPublicsearch (DATASET).xlsx`. It is approximately 842.8 MiB, has one sheet called `BERPublicsearch`, and contains 1,048,575 non-empty data rows with 211 raw columns.

**Canonical extract:** `data/interim/ber_canonical_all_columns.parquet` is the full safety-net extract. It preserves all 211 original SEAI columns and adds 5 helper fields, giving 216 columns in total. This file prevents the project from being locked into the earlier narrow selected extract and avoids repeatedly streaming the large Excel workbook.

**Main working dataset:** `data/processed/ber_clean_existing_v2.parquet` is now the main dataset for EDA, Model A, SHAP, technical priority scoring, and simple sensitivity checks. It contains 824,395 cleaned existing-dwelling records and 245 columns. Cleaning v2 retained 78.620509% of the original raw rows. The assessment-year range is 2009-2026.

**v1 status:** `data/processed/ber_clean_existing_v1.parquet` is superseded. It remains useful as a pilot/proof-of-process cleaning run from the earlier narrow selected extract, but v2 replaces it for all future analysis.

**Methodology correction:** The project has corrected for the target-leakage concern. `BerRating` and `CO2Rating` are calculated BER/DEAP outputs, so the core modelling strategy focuses on a restricted low-information screening model. The restricted model tests whether high-energy/high-emission dwellings can be identified using observable features. A full technical model may still be attempted as optional/stretch work, but it is no longer required for the main dissertation argument and should not be overclaimed as independent prediction of real-world household energy use.

**Current position:** Data architecture, canonical extraction, cleaning v2, cleaning rationale documentation, pre-EDA validation, EDA v2, and methodology/scope correction are complete. Core modelling has not started yet.

**Next step:** The next modelling script is `src/09_model_a_screening_v1.py`. It should build baseline and tree-based restricted screening models, treat top-risk screening metrics as primary, keep continuous regression metrics secondary, and avoid SHAP until the next explainability step.

## Key Pipeline Files

- `src/audit_ber_excel.py`
- `src/profile_ber_full.py`
- `src/02_target_outlier_audit.py`
- `src/03_create_clean_dataset_v1.py`
- `src/04_create_canonical_parquet.py`
- `src/05_create_clean_dataset_v2_from_canonical.py`
- `src/06_pre_eda_validation_v2.py`
- `src/07_eda_v2.py`
- `src/08_post_eda_model_a_design.py`
- `src/09_model_a_pretraining_patch_v1.py`

## Key Documentation

- `reports/notes/project_review_so_far.md`
- `reports/notes/methodology_decision_log.md`
- `reports/notes/key_papers_decision_log.md`
- `reports/notes/review_before_eda_v2.md`
- `reports/notes/canonical_extract_notes.md`
- `reports/notes/cleaning_v2_notes.md`
- `reports/notes/model_a_design_v1.md`
- `reports/notes/review_before_model_a_training.md`
- `reports/notes/model_b_lightweight_benchmark_note.md`
