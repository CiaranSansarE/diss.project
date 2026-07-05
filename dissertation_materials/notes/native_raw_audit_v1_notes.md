# Native Raw Audit V1 Notes

## Purpose

This audit checks whether the current project source may be Excel-truncated. The current xlsx source has 1,048,575 data rows, which equals Excel's maximum row capacity minus one header row.

## Files found

Files found in `data/raw/`: 1

- Zip files found: 0
- CSV/TXT/TSV files found: 0
- Excel files found: 1

- `data\raw\BERPublicsearch (DATASET).xlsx` (.xlsx): 883700584 bytes / 842.763 MiB

## Excel row-limit warning

Excel row-limit warning: **yes**

Any sheet reported with `excel_row_limit_warning = yes` has either 1,048,576 total rows or 1,048,575 estimated data rows.

## Native CSV/text availability

Native CSV/text file found: **no**

## Row-count comparison

- No native CSV/text row count is available.

## Recommendation

No native CSV/text file found. Re-download the zipped SEAI BER full dataset and extract the CSV/text file without opening in Excel.

## Next step

Re-download the zipped full SEAI BER Research Tool dataset, keep the zip unchanged, and extract the native CSV/text file without opening it in Excel.
