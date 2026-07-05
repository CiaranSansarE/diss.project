# Cleaning V1 Notes

## Context

This script creates the first cleaned modelling dataset for existing residential dwellings in the SEAI BER Research Tool dataset. It starts from the selected audit parquet extract and does not read or modify the raw Excel workbook.

No machine learning model is built in this step.

## Run Summary

- Timestamp: 2026-06-06 15:57:54
- Input file: `data\interim\ber_selected_audit.parquet`
- Starting rows: 1,048,575
- Final cleaned rows: 824,395
- Percent retained: 78.620509%

## Cleaning Steps

- Step 1: Keep existing ratings; removed 219,220 rows (20.9065%).
- Step 2: Remove missing target values; removed 0 rows (0.0000%).
- Step 3: Remove non-positive BER ratings; removed 3,334 rows (0.4020%).
- Step 4: Remove negative CO2 ratings; removed 255 rows (0.0309%).
- Step 5: Remove extreme high BER ratings; removed 729 rows (0.0883%).
- Step 6: Remove extreme high CO2 ratings; removed 1 rows (0.0001%).
- Step 7: Remove non-positive floor area; removed 0 rows (0.0000%).
- Step 8: Remove extreme high floor area; removed 44 rows (0.0053%).
- Step 9: Remove future construction years; removed 1 rows (0.0001%).
- Step 10: Remove invalid assessment years; removed 596 rows (0.0722%).
- Step 11: Set implausible U-values to missing; removed 0 rows (0.0000%).
- Step 12: Set extreme heating efficiency to missing; removed 0 rows (0.0000%).
- Step 13: Set extreme water heating efficiency to missing; removed 0 rows (0.0000%).

## Rule Rationale

- Existing dwellings only: non-existing ratings are outside the dissertation cohort, so Step 1 defines the modelling population.
- Target validity: rows with missing BER/CO2, non-positive BER, negative CO2, or extreme target values are removed because they would undermine target construction and EDA.
- Floor area validity: non-positive floor area is physically invalid; floor area above 1,000 sq m is treated as outside the v1 residential modelling scope based on the outlier audit.
- Temporal validity: construction years and assessment years after 2026 are impossible for this project timeline. Assessment years before 2009 or failed assessment-date parses are also removed so `construction_age` and EDA timelines are meaningful.
- Predictor sanitisation: implausible U-values and extreme system efficiencies are set to missing rather than causing row removal because the target values can still be usable and the missingness is captured by `uncertainty_penalty`.
- Heating efficiency above 100 is not automatically removed because these fields may include BER adjustment conventions or high-efficiency systems; v1 only sanitises the much more extreme >1000 values.
- Cleaning rules are based on the audit evidence saved in the earlier outlier tables and should be sensitivity-tested before final modelling.

## Outputs

- `outputs\tables\column_name_mapping_v1.csv`
- `data\processed\ber_clean_existing_v1.parquet`
- `data\processed\ber_clean_existing_v1_sample_50000.csv`
- `outputs\tables\cleaning_log_v1.csv`
- `outputs\tables\cleaning_rationale_v1.csv`
- `outputs\tables\clean_sample_summary_v1.csv`
- `outputs\tables\clean_energy_rating_counts_v1.csv`
- `outputs\tables\clean_dwelling_type_counts_v1.csv`
- `outputs\tables\clean_heating_fuel_counts_v1.csv`
- `reports\notes\cleaning_v1_notes.md`

## Notes For Modelling

- Cleaning flags are retained for auditability.
- U-values and extreme system efficiencies are set to missing rather than used as row-exclusion criteria.
- `uncertainty_penalty` counts missing or implausible values across the selected fabric, efficiency, heating fuel, and ventilation fields.
- Invalid assessment-year rows remaining after cleaning: 0.
- Review this v1 cleaning log before deriving the final retrofit prioritisation target.
