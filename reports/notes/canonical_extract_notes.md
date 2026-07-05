# Canonical Extract Notes

## Extraction Summary

- Extraction date/time: 2026-06-06 16:36:12
- Raw input path: `data\raw\BERPublicsearch (DATASET).xlsx`
- Output parquet path: `data\interim\ber_canonical_all_columns.parquet`
- Raw workbook file size: 883,700,584 bytes (842.8 MiB / 0.82 GiB)
- Sheet name: `BERPublicsearch`
- Number of raw columns: 211
- Number of output columns: 216
- Number of rows written: 1,048,575
- Chunk size: 50,000
- Preview rows written: 1,000

## Reason For Creating This Extract

The earlier cleaned v1 dataset was built from a narrow selected extract. This canonical Parquet extract preserves all 211 raw workbook columns so future EDA, cleaning, modelling, SHAP, clustering, and sensitivity analysis are not locked into the earlier pre-EDA column set.

This file is a derived analysis copy. The raw Excel workbook remains unchanged and should continue to be treated as the source of record.

Feature selection will happen later. Not all 211 raw columns will be used for modelling, especially because detailed BER technical inputs need careful treatment to avoid target-leakage or tautological prediction of BER/CO2 outputs.

Raw workbook columns are stored as nullable strings in the canonical Parquet file for chunk-to-chunk schema stability. Later cleaning, EDA, and modelling scripts should explicitly coerce selected variables to numeric, datetime, or categorical types as needed.

## Helper Fields Added

- `DateOfAssessment_raw`: whitespace-normalised date string.
- `DateOfAssessment_parsed`: strict parsed assessment date.
- `assessment_year`: year extracted from the parsed assessment date.
- `flag_assessment_year_invalid`: true where the assessment date is missing/unparseable, before 2009, or after 2026.
- `flag_after_ber_scale_change`: true where the parsed assessment date is after 2026-05-24.
