# Cleaning Native V1 Notes

## Purpose

This cleaned dataset rebuilds the working BER dataset from the full native SEAI text source after the Excel truncation issue was identified.

## Source

- Native canonical input path: `data/interim/ber_canonical_all_columns_native_v1.parquet`
- Native canonical row count: 1,411,418
- Old Excel source: `data/raw/BERPublicsearch (DATASET).xlsx`
- The old Excel source was truncated at 1,048,575 data rows.
- Previous xlsx-based cleaned v2 is pilot/proof-of-process only.

## Cleaning rules

- Step 1: Keep existing ratings removed 254,566 rows; rows after: 1,156,852.
- Step 2: Remove missing target values removed 0 rows; rows after: 1,156,852.
- Step 3: Remove non-positive BER ratings removed 3,572 rows; rows after: 1,153,280.
- Step 4: Remove negative CO2 ratings removed 292 rows; rows after: 1,152,988.
- Step 5: Remove extreme high BER ratings removed 1,083 rows; rows after: 1,151,905.
- Step 6: Remove extreme high CO2 ratings removed 1 rows; rows after: 1,151,904.
- Step 7: Remove missing or non-positive floor area removed 0 rows; rows after: 1,151,904.
- Step 8: Remove extreme high floor area removed 52 rows; rows after: 1,151,852.
- Step 9: Remove future construction years removed 3 rows; rows after: 1,151,849.
- Step 10: Remove invalid assessment years removed 607 rows; rows after: 1,151,242.
- Step 11: Set implausible U-values to missing removed 0 rows; rows after: 1,151,242.
- Step 12: Set extreme heating efficiency to missing removed 0 rows; rows after: 1,151,242.
- Step 13: Set extreme water heating efficiency to missing removed 0 rows; rows after: 1,151,242.

## Final cleaned dataset

- Final rows: 1,151,242
- Final columns: 248
- Percent retained: 81.566340%
- Assessment-year range: 2009 to 2026
- Post-scale-change records: 6,821 (0.592491%)
- Mean `berrating`: 233.8933
- Median `berrating`: 202.3200
- Mean `co2rating`: 53.4915
- Median `co2rating`: 44.3500
- `construction_age < 0` count: 69

## Comparison with old xlsx-based v2

Native v1 has 326,847 more cleaned rows than old xlsx-based v2. Key target summaries should now be reviewed in `outputs/tables/native_clean_vs_xlsx_v2_summary_comparison_v1.csv` before final EDA and modelling are rerun.

## Important caution

The native_v1 cleaned dataset should now replace xlsx-based v2 as the main working dataset for final EDA, Model A, SHAP and technical priority score.

## Next step

Run a comparison review between xlsx v2 and native_v1, then rerun EDA on native_v1.
