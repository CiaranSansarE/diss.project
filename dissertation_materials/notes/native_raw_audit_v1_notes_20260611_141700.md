# Native Raw Audit V1 Notes

## Purpose

This audit checks whether the current project source may be Excel-truncated. The current xlsx source has 1,048,575 data rows, which equals Excel's maximum row capacity minus one header row.

## Files found

Files found in `data/raw/`: 3

- Zip files found: 0
- CSV/TXT/TSV files found: 2
- Excel files found: 1

- `data\raw\BERPublicSearch (3)\BERPublicsearch.txt` (.txt): 1495226699 bytes / 1425.959 MiB
- `data\raw\BERPublicSearch (3)\ReadMe.txt` (.txt): 808 bytes / 0.001 MiB
- `data\raw\BERPublicsearch (DATASET).xlsx` (.xlsx): 883700584 bytes / 842.763 MiB

## Excel row-limit warning

Excel row-limit warning: **yes**

Any sheet reported with `excel_row_limit_warning = yes` has either 1,048,576 total rows or 1,048,575 estimated data rows.

## Native CSV/text availability

Native CSV/text file found: **yes**

## Row-count comparison

- `data\raw\BERPublicSearch (3)\BERPublicsearch.txt`: 1411418 estimated data rows; larger_than_excel_limited_file.
- `data\raw\BERPublicSearch (3)\ReadMe.txt`: 11 estimated data rows; smaller_than_excel_limited_file.

## Recommendation

Native CSV/text file found and appears larger than Excel-limited file. Rebuild the canonical parquet from native source.

## Next step

Proceed to native canonical rebuild.
