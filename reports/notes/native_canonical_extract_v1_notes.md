# Native Canonical Extract V1 Notes

## Purpose

This extract creates a new canonical parquet directly from the native SEAI BER text file, without using Excel.

## Why the rebuild was required

The previous source file, `data/raw/BERPublicsearch (DATASET).xlsx`, has 1,048,575 data rows. That is exactly Excel's row limit minus one header row, which indicates the xlsx-based pipeline may be truncated. The native text source contains 1,411,418 data rows, which is 362,843 more rows than the Excel-limited file.

All previous xlsx-based EDA, Model A, and SHAP outputs are provisional until rebuilt on the native dataset.

## Native file used

- Path: `data\raw\BERPublicSearch (3)\BERPublicsearch.txt`
- Size: 1,495,226,699 bytes / 1425.959 MiB
- Encoding: `utf-8-sig`
- Encoding error handling: `replace`
- Delimiter: tab
- Native data rows read: 1,411,418
- Native columns: 211

## Row-count comparison with Excel source

- Excel xlsx rows: 1,048,575
- Native text rows: 1,411,418
- Additional rows in native: 362,843
- Percent more rows than Excel: 34.603438%
- Conclusion: The previous Excel-based source was truncated and should be treated as pilot/proof-of-process only.

## Canonical output created

- Output parquet: `data\interim\ber_canonical_all_columns_native_v1.parquet`
- Output canonical rows: 1,411,418
- Output canonical columns: 216

## Helper fields added

- `DateOfAssessment_raw`
- `DateOfAssessment_parsed`
- `assessment_year`
- `flag_assessment_year_invalid`
- `flag_after_ber_scale_change`

## Assessment-year range

- Minimum valid assessment year: 2009
- Maximum valid assessment year: 2026
- Invalid assessment-year records: 2,749

## TypeofRating summary

- Existing       : 1,156,852 (81.9638%)
- Final          : 214,090 (15.1684%)
- Provisional    : 40,476 (2.8678%)

## EnergyRating summary

- A2: 173,049 (12.2606%)
- C2: 146,224 (10.3601%)
- C1: 142,759 (10.1146%)
- C3: 132,100 (9.3594%)
- B3: 124,258 (8.8038%)
- D1: 122,571 (8.6842%)
- D2: 103,948 (7.3648%)
- A3: 90,198 (6.3906%)
- G : 73,939 (5.2386%)
- B2: 70,609 (5.0027%)
- E1: 60,203 (4.2654%)
- F : 49,146 (3.4820%)
- E2: 47,263 (3.3486%)
- B1: 44,695 (3.1667%)
- A1: 21,247 (1.5054%)

## Post-scale-change record count

- Post-scale-change records after 24 May 2026: 8,138
- Percent of native canonical rows: 0.576583%

## Next step

Create `ber_clean_existing_native_v1.parquet` from this native canonical extract using the documented cleaning logic. Then compare the xlsx-based v2 outputs against the native-based cleaned dataset before rerunning EDA, Model A, SHAP, and the technical priority score.
