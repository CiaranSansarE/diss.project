# Full BER Profile Notes

## Context

This profile supports the MSc Business Analytics dissertation on retrofit prioritisation using the SEAI BER Research Tool dataset.

The raw workbook was read with `openpyxl` in read-only mode. The workbook was not modified, and no modelling was performed.

## Run Summary

- Timestamp: 2026-06-06 15:00:41
- Raw workbook: `data\raw\BERPublicsearch (DATASET).xlsx`
- File size: 883,700,584 bytes (842.8 MiB / 0.82 GiB)
- Worksheet profiled: `BERPublicsearch`
- Worksheet approx max rows: 1048576
- Worksheet approx max columns: 211
- Header column count: 211
- Total non-empty data rows: 1,048,575
- Sample rows written: 10,000

## Data Handling Rules

- A data row is counted only if at least one cell is non-empty.
- `None` and whitespace-only strings are counted as missing.
- Numeric summaries use parseable numeric values only.
- Non-blank values that cannot be parsed as numbers are counted as `invalid_non_numeric` in numeric summaries.
- Categorical value counts include an explicit `<MISSING>` category.

## Requested Key Columns

- Missing requested numeric columns: none
- Missing requested categorical columns: none

## Outputs

- `data\interim\ber_sample_10000.csv`
- `outputs\tables\full_missingness_summary.csv`
- `outputs\tables\key_numeric_summary.csv`
- `outputs\tables\key_category_counts.csv`
- `outputs\tables\target_variable_summary.csv`
- `reports\notes\full_profile_notes.md`

## Next Steps

- Review full missingness before choosing modelling-ready fields.
- Check category levels for rare, ambiguous, or inconsistent labels.
- Confirm whether the dissertation target should be `EnergyRating`, `BerRating`, or a derived retrofit-priority target before modelling.
- Do not load the full Excel workbook into pandas without a memory-safe conversion plan.
