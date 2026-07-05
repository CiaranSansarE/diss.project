# Data Audit Notes

## Project Context

Project title: Which Irish Homes Should Be Retrofitted First? Explainable Machine Learning for Residential Retrofit Prioritisation Using the SEAI BER Dataset.

This is a safe first-pass audit. It does not modify the raw workbook and does not run any machine learning.

## Raw Workbook Check

- Audit timestamp: 2026-06-06 14:40:31
- Workbook path: `data\raw\BERPublicsearch (DATASET).xlsx`
- File exists: yes
- File size: 883,700,584 bytes (842.8 MiB / 0.82 GiB)

## Workbook Metadata

| Sheet name | Approx max rows | Approx max columns | State |
| --- | ---: | ---: | --- |
| BERPublicsearch | 1048576 | 211 | visible |

## Sample Loaded

- Sample sheet: `BERPublicsearch`
- Requested sample rows: 1,000
- Loaded sample shape: 1,000 rows x 211 columns

## Saved Outputs

- Sample rows: `data\interim\ber_sample_1000.csv`
- Column inventory: `outputs\tables\column_inventory.csv`
- Data types: `outputs\tables\data_types_sample.csv`
- Missingness summary: `outputs\tables\missingness_sample.csv`

## Initial Notes And Next Steps

- Review `column_inventory.csv` for expected BER fields and naming issues.
- Review `data_types_sample.csv` before deciding on cleaning rules.
- Review `missingness_sample.csv` to identify columns needing careful treatment.
- Confirm the modelling target and exclusion rules before any feature engineering.
- Avoid full-workbook loading until memory-safe import options are decided.
