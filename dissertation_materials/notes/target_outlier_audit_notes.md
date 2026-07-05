# Target Outlier Audit Notes

## Context

This audit supports the MSc Business Analytics dissertation on Irish residential retrofit prioritisation using the SEAI BER Research Tool dataset.

The raw workbook was streamed with `openpyxl` in read-only mode. The raw file was not modified, and no modelling was performed.

## Run Summary

- Timestamp: 2026-06-06 15:21:37
- Raw workbook: `data\raw\BERPublicsearch (DATASET).xlsx`
- File size: 883,700,584 bytes (842.8 MiB / 0.82 GiB)
- Worksheet: `BERPublicsearch`
- Worksheet approx max rows: 1048576
- Worksheet approx max columns: 211
- Header column count: 211
- Selected data rows streamed: 1,048,575
- Selected Parquet rows written: 1,048,575
- CSV sample rows written: 50,000
- Development row limit: none

## Selected Columns

- `CountyName`
- `DwellingTypeDescr`
- `Year_of_Construction`
- `TypeofRating`
- `EnergyRating`
- `BerRating`
- `CO2Rating`
- `GroundFloorArea(sq m)`
- `MainSpaceHeatingFuel`
- `MainWaterHeatingFuel`
- `HSMainSystemEfficiency`
- `WHMainSystemEff`
- `UValueWall`
- `UValueRoof`
- `UValueFloor`
- `UValueWindow`
- `VentilationMethod`
- `DateOfAssessment`
- `PurposeOfRating`

## Handling Rules

- Only the selected columns were extracted from the workbook.
- `None` and whitespace-only strings were treated as missing.
- Numeric summaries used parseable numeric values only.
- Non-blank text in numeric columns was counted as `invalid_non_numeric`.
- Extreme-record samples retain selected columns plus source row metadata.

## Outputs

- `data\interim\ber_selected_audit.parquet`
- `data\interim\ber_selected_audit_sample_50000.csv`
- `outputs\tables\target_quantile_summary.csv`
- `outputs\tables\outlier_rule_counts.csv`
- `outputs\tables\extreme_records_ber_high.csv`
- `outputs\tables\extreme_records_ber_low.csv`
- `outputs\tables\extreme_records_co2_high.csv`
- `outputs\tables\extreme_records_co2_low.csv`
- `outputs\tables\extreme_records_floor_area_high.csv`
- `outputs\tables\extreme_records_future_years.csv`
- `reports\notes\target_outlier_audit_notes.md`

## Next Steps

- Review quantiles before setting any cleaning thresholds.
- Inspect extreme-record samples to distinguish data errors from genuine unusual homes.
- Record any exclusion or winsorisation decisions before modelling.
