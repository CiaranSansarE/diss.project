"""Create canonical Parquet from the native SEAI BER text extract.

This script reads the native tab-delimited BER text file directly with Python.
It does not use Excel, does not modify the raw file, and does not overwrite the
older xlsx-based canonical or cleaned datasets.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "BERPublicSearch (3)" / "BERPublicsearch.txt"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
TEMP_PARQUET_BASE = OUTPUT_PARQUET.with_suffix(".parquet.in_progress")

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

COLUMN_INVENTORY_FILE = TABLES_DIR / "native_canonical_column_inventory_v1.csv"
BASIC_PROFILE_FILE = TABLES_DIR / "native_canonical_basic_profile_v1.csv"
YEAR_DISTRIBUTION_FILE = TABLES_DIR / "native_canonical_year_distribution_v1.csv"
TYPE_DISTRIBUTION_FILE = TABLES_DIR / "native_canonical_typeofrating_distribution_v1.csv"
ENERGY_DISTRIBUTION_FILE = TABLES_DIR / "native_canonical_energy_rating_distribution_v1.csv"
ROW_COUNT_COMPARISON_FILE = TABLES_DIR / "native_vs_excel_raw_row_count_comparison_v1.csv"
NOTES_FILE = NOTES_DIR / "native_canonical_extract_v1_notes.md"

ENCODING = "utf-8-sig"
ENCODING_ERRORS = "replace"
DELIMITER = "\t"
CHUNK_SIZE = 50_000
EXPECTED_NATIVE_COLUMNS = 211
EXCEL_XLSX_ROWS = 1_048_575
SCALE_CHANGE_CUTOFF = pd.Timestamp("2026-05-24")

HELPER_COLUMNS = [
    "DateOfAssessment_raw",
    "DateOfAssessment_parsed",
    "assessment_year",
    "flag_assessment_year_invalid",
    "flag_after_ber_scale_change",
]


def ensure_dirs() -> None:
    """Create output directories if needed."""
    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def require_absent(path: Path) -> None:
    """Prevent accidental overwrites of generated outputs."""
    if path.exists():
        raise FileExistsError(f"Output already exists and will not be overwritten: {path}")


def check_outputs_absent() -> None:
    """Fail early if exact native v1 outputs already exist."""
    for path in [
        OUTPUT_PARQUET,
        COLUMN_INVENTORY_FILE,
        BASIC_PROFILE_FILE,
        YEAR_DISTRIBUTION_FILE,
        TYPE_DISTRIBUTION_FILE,
        ENERGY_DISTRIBUTION_FILE,
        ROW_COUNT_COMPARISON_FILE,
        NOTES_FILE,
    ]:
        require_absent(path)


def make_temp_parquet_path() -> Path:
    """Choose a non-overwriting temporary Parquet path for this run."""
    if not TEMP_PARQUET_BASE.exists():
        return TEMP_PARQUET_BASE
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return OUTPUT_PARQUET.with_name(f"{OUTPUT_PARQUET.name}.in_progress_{timestamp}")


def snake_case(name: str) -> str:
    """Create a readable snake_case version of a native column name."""
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", str(name).strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_").lower()
    return cleaned or "unnamed_column"


def normalise_name(name: str) -> str:
    """Normalise names for loose source-column matching."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def find_column(columns: list[str], candidates: list[str]) -> str | None:
    """Find a source column by exact or normalised name."""
    lookup = {normalise_name(col): col for col in columns}
    for candidate in candidates:
        key = normalise_name(candidate)
        if key in lookup:
            return lookup[key]
    return None


def rel_path(path: Path) -> str:
    """Return a project-relative path when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def read_header() -> list[str]:
    """Read the native file header without loading data rows."""
    header = pd.read_csv(
        RAW_FILE,
        sep=DELIMITER,
        encoding=ENCODING,
        encoding_errors=ENCODING_ERRORS,
        quoting=csv.QUOTE_NONE,
        nrows=0,
    ).columns.astype(str).tolist()
    if len(header) != EXPECTED_NATIVE_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_NATIVE_COLUMNS} native columns, found {len(header)} columns."
        )
    duplicates = pd.Series(header)[pd.Series(header).duplicated()].tolist()
    if duplicates:
        raise ValueError(f"Duplicate native column names found: {duplicates}")
    return header


def make_schema(native_columns: list[str]) -> pa.Schema:
    """Create a stable Parquet schema for chunked writing."""
    fields = [(col, pa.string()) for col in native_columns]
    fields.extend(
        [
            ("DateOfAssessment_raw", pa.string()),
            ("DateOfAssessment_parsed", pa.timestamp("ns")),
            ("assessment_year", pa.int16()),
            ("flag_assessment_year_invalid", pa.bool_()),
            ("flag_after_ber_scale_change", pa.bool_()),
        ]
    )
    return pa.schema(fields)


def clean_date_strings(series: pd.Series) -> pd.Series:
    """Convert dates to strings and normalise whitespace for parsing."""
    return (
        series.astype("string")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def add_helper_fields(chunk: pd.DataFrame, date_column: str | None) -> pd.DataFrame:
    """Add canonical helper fields to a chunk."""
    if date_column and date_column in chunk.columns:
        raw_dates = chunk[date_column].astype("string")
    else:
        raw_dates = pd.Series(pd.NA, index=chunk.index, dtype="string")

    cleaned_dates = clean_date_strings(raw_dates)
    parsed_dates = pd.to_datetime(
        cleaned_dates,
        format="%b %d %Y %I:%M%p",
        errors="coerce",
    )
    assessment_year = parsed_dates.dt.year.astype("Int16")
    invalid_year = (
        cleaned_dates.isna()
        | cleaned_dates.eq("")
        | parsed_dates.isna()
        | assessment_year.lt(2009).fillna(False)
        | assessment_year.gt(2026).fillna(False)
    ).astype("bool")
    after_scale_change = (parsed_dates > SCALE_CHANGE_CUTOFF).fillna(False).astype("bool")
    parsed_dates_for_output = pd.to_datetime(
        parsed_dates.mask(invalid_year),
        errors="coerce",
    )

    out = chunk.copy()
    out["DateOfAssessment_raw"] = raw_dates
    out["DateOfAssessment_parsed"] = parsed_dates_for_output
    out["assessment_year"] = assessment_year
    out["flag_assessment_year_invalid"] = invalid_year
    out["flag_after_ber_scale_change"] = after_scale_change
    return out


def update_counter(counter: Counter, values: pd.Series) -> None:
    """Update a counter while retaining missing values as Missing."""
    counter.update(values.astype("string").fillna("Missing").tolist())


def dataframe_from_counter(counter: Counter, value_name: str, total_rows: int) -> pd.DataFrame:
    """Convert a counter to a sorted distribution table."""
    rows = []
    for value, count in counter.most_common():
        rows.append(
            {
                value_name: value,
                "count": count,
                "percent": round((count / total_rows) * 100, 6) if total_rows else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=[value_name, "count", "percent"])


def create_row_count_comparison(native_rows: int) -> pd.DataFrame:
    """Create raw native vs Excel-limited row-count comparison."""
    additional_rows = native_rows - EXCEL_XLSX_ROWS
    percent_more = (additional_rows / EXCEL_XLSX_ROWS) * 100 if EXCEL_XLSX_ROWS else 0.0
    if native_rows > EXCEL_XLSX_ROWS:
        conclusion = (
            "The previous Excel-based source was truncated and should be treated as "
            "pilot/proof-of-process only."
        )
    elif native_rows == EXCEL_XLSX_ROWS:
        conclusion = "Native text row count equals the Excel-limited file; verify source documentation."
    else:
        conclusion = "Native text row count is lower than the Excel-limited file; verify the native source."
    return pd.DataFrame(
        [
            {
                "excel_xlsx_rows": EXCEL_XLSX_ROWS,
                "native_text_rows": native_rows,
                "additional_rows_in_native": additional_rows,
                "percent_more_rows_than_excel": round(percent_more, 6),
                "conclusion": conclusion,
            }
        ]
    )


def write_notes(
    native_rows: int,
    native_columns: int,
    canonical_columns: int,
    year_min: int | None,
    year_max: int | None,
    invalid_year_count: int,
    post_scale_count: int,
    type_df: pd.DataFrame,
    energy_df: pd.DataFrame,
    row_comparison_df: pd.DataFrame,
) -> None:
    """Write native canonical extract notes."""
    file_size_bytes = RAW_FILE.stat().st_size
    file_size_mib = file_size_bytes / (1024 * 1024)
    post_scale_percent = (post_scale_count / native_rows) * 100 if native_rows else 0.0

    type_lines = "\n".join(
        f"- {row['typeofrating']}: {int(row['count']):,} ({row['percent']:.4f}%)"
        for _, row in type_df.head(10).iterrows()
    ) or "- No `TypeofRating` column found."

    energy_lines = "\n".join(
        f"- {row['energyrating']}: {int(row['count']):,} ({row['percent']:.4f}%)"
        for _, row in energy_df.head(15).iterrows()
    ) or "- No `EnergyRating` column found."

    comparison = row_comparison_df.iloc[0]
    notes = f"""# Native Canonical Extract V1 Notes

## Purpose

This extract creates a new canonical parquet directly from the native SEAI BER text file, without using Excel.

## Why the rebuild was required

The previous source file, `data/raw/BERPublicsearch (DATASET).xlsx`, has 1,048,575 data rows. That is exactly Excel's row limit minus one header row, which indicates the xlsx-based pipeline may be truncated. The native text source contains {native_rows:,} data rows, which is {int(comparison['additional_rows_in_native']):,} more rows than the Excel-limited file.

All previous xlsx-based EDA, Model A, and SHAP outputs are provisional until rebuilt on the native dataset.

## Native file used

- Path: `{rel_path(RAW_FILE)}`
- Size: {file_size_bytes:,} bytes / {file_size_mib:.3f} MiB
- Encoding: `{ENCODING}`
- Encoding error handling: `{ENCODING_ERRORS}`
- Delimiter: tab
- Native data rows read: {native_rows:,}
- Native columns: {native_columns}

## Row-count comparison with Excel source

- Excel xlsx rows: {EXCEL_XLSX_ROWS:,}
- Native text rows: {native_rows:,}
- Additional rows in native: {int(comparison['additional_rows_in_native']):,}
- Percent more rows than Excel: {comparison['percent_more_rows_than_excel']:.6f}%
- Conclusion: {comparison['conclusion']}

## Canonical output created

- Output parquet: `{rel_path(OUTPUT_PARQUET)}`
- Output canonical rows: {native_rows:,}
- Output canonical columns: {canonical_columns}

## Helper fields added

- `DateOfAssessment_raw`
- `DateOfAssessment_parsed`
- `assessment_year`
- `flag_assessment_year_invalid`
- `flag_after_ber_scale_change`

## Assessment-year range

- Minimum valid assessment year: {year_min}
- Maximum valid assessment year: {year_max}
- Invalid assessment-year records: {invalid_year_count:,}

## TypeofRating summary

{type_lines}

## EnergyRating summary

{energy_lines}

## Post-scale-change record count

- Post-scale-change records after 24 May 2026: {post_scale_count:,}
- Percent of native canonical rows: {post_scale_percent:.6f}%

## Next step

Create `ber_clean_existing_native_v1.parquet` from this native canonical extract using the documented cleaning logic. Then compare the xlsx-based v2 outputs against the native-based cleaned dataset before rerunning EDA, Model A, SHAP, and the technical priority score.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def write_outputs(
    native_columns: list[str],
    total_rows: int,
    non_null_counts: Counter,
    year_counter: Counter,
    type_counter: Counter,
    energy_counter: Counter,
    valid_year_min: int | None,
    valid_year_max: int | None,
    invalid_year_count: int,
    post_scale_count: int,
) -> None:
    """Write profile tables and notes."""
    canonical_columns = native_columns + HELPER_COLUMNS
    inventory_rows = []
    for col in canonical_columns:
        is_helper = col in HELPER_COLUMNS
        non_null = int(non_null_counts.get(col, 0))
        missing = total_rows - non_null
        if col == "DateOfAssessment_parsed":
            dtype = "datetime64[ns]"
        elif col == "assessment_year":
            dtype = "Int16"
        elif col in {"flag_assessment_year_invalid", "flag_after_ber_scale_change"}:
            dtype = "bool"
        else:
            dtype = "string"
        inventory_rows.append(
            {
                "original_native_column_name": "" if is_helper else col,
                "normalised_column_name": col if is_helper else snake_case(col),
                "column_source": "helper" if is_helper else "native_raw",
                "dtype": dtype,
                "non_null_count": non_null,
                "missing_count": missing,
                "missing_percent": round((missing / total_rows) * 100, 6) if total_rows else 0.0,
            }
        )
    column_inventory = pd.DataFrame(inventory_rows)

    post_scale_percent = (post_scale_count / total_rows) * 100 if total_rows else 0.0
    basic_profile = pd.DataFrame(
        [
            {"metric": "raw_native_row_count", "value": total_rows},
            {"metric": "raw_native_column_count", "value": len(native_columns)},
            {"metric": "output_canonical_row_count", "value": total_rows},
            {"metric": "output_canonical_column_count", "value": len(canonical_columns)},
            {"metric": "assessment_year_min", "value": valid_year_min},
            {"metric": "assessment_year_max", "value": valid_year_max},
            {"metric": "count_invalid_assessment_year", "value": invalid_year_count},
            {"metric": "count_post_scale_change", "value": post_scale_count},
            {"metric": "percent_post_scale_change", "value": round(post_scale_percent, 6)},
        ]
    )

    year_distribution = dataframe_from_counter(year_counter, "assessment_year", total_rows)
    type_distribution = dataframe_from_counter(type_counter, "typeofrating", total_rows)
    energy_distribution = dataframe_from_counter(energy_counter, "energyrating", total_rows)
    row_comparison = create_row_count_comparison(total_rows)

    column_inventory.to_csv(COLUMN_INVENTORY_FILE, index=False)
    basic_profile.to_csv(BASIC_PROFILE_FILE, index=False)
    year_distribution.to_csv(YEAR_DISTRIBUTION_FILE, index=False)
    type_distribution.to_csv(TYPE_DISTRIBUTION_FILE, index=False)
    energy_distribution.to_csv(ENERGY_DISTRIBUTION_FILE, index=False)
    row_comparison.to_csv(ROW_COUNT_COMPARISON_FILE, index=False)
    write_notes(
        native_rows=total_rows,
        native_columns=len(native_columns),
        canonical_columns=len(canonical_columns),
        year_min=valid_year_min,
        year_max=valid_year_max,
        invalid_year_count=invalid_year_count,
        post_scale_count=post_scale_count,
        type_df=type_distribution,
        energy_df=energy_distribution,
        row_comparison_df=row_comparison,
    )


def process_native_file() -> dict[str, Any]:
    """Read native text chunks, write Parquet, and collect profile statistics."""
    native_columns = read_header()
    date_column = find_column(native_columns, ["DateOfAssessment"])
    type_column = find_column(native_columns, ["TypeofRating"])
    energy_column = find_column(native_columns, ["EnergyRating"])
    schema = make_schema(native_columns)
    all_columns = native_columns + HELPER_COLUMNS

    total_rows = 0
    invalid_year_count = 0
    post_scale_count = 0
    valid_year_min: int | None = None
    valid_year_max: int | None = None
    non_null_counts: Counter = Counter()
    year_counter: Counter = Counter()
    type_counter: Counter = Counter()
    energy_counter: Counter = Counter()

    writer: pq.ParquetWriter | None = None
    temp_parquet = make_temp_parquet_path()
    try:
        for chunk_index, chunk in enumerate(
            pd.read_csv(
                RAW_FILE,
                sep=DELIMITER,
                encoding=ENCODING,
                encoding_errors=ENCODING_ERRORS,
                dtype="string",
                keep_default_na=False,
                na_values=[""],
                quoting=csv.QUOTE_NONE,
                chunksize=CHUNK_SIZE,
                low_memory=False,
            ),
            start=1,
        ):
            chunk = chunk[native_columns]
            chunk = add_helper_fields(chunk, date_column)
            total_rows += len(chunk)

            invalid_year_count += int(chunk["flag_assessment_year_invalid"].sum())
            post_scale_count += int(chunk["flag_after_ber_scale_change"].sum())

            valid_years = chunk.loc[
                ~chunk["flag_assessment_year_invalid"], "assessment_year"
            ].dropna()
            if not valid_years.empty:
                chunk_min = int(valid_years.min())
                chunk_max = int(valid_years.max())
                valid_year_min = chunk_min if valid_year_min is None else min(valid_year_min, chunk_min)
                valid_year_max = chunk_max if valid_year_max is None else max(valid_year_max, chunk_max)

            for col in all_columns:
                non_null_counts[col] += int(chunk[col].notna().sum())

            update_counter(year_counter, chunk["assessment_year"].astype("string").fillna("Missing"))
            if type_column:
                update_counter(type_counter, chunk[type_column])
            if energy_column:
                update_counter(energy_counter, chunk[energy_column])

            table = pa.Table.from_pandas(chunk[all_columns], schema=schema, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(
                    temp_parquet,
                    schema,
                    compression="snappy",
                    use_dictionary=True,
                )
            writer.write_table(table)

            if chunk_index == 1 or total_rows % 250_000 < CHUNK_SIZE:
                print(f"Processed {total_rows:,} native rows...")
    finally:
        if writer is not None:
            writer.close()

    temp_parquet.rename(OUTPUT_PARQUET)
    write_outputs(
        native_columns=native_columns,
        total_rows=total_rows,
        non_null_counts=non_null_counts,
        year_counter=year_counter,
        type_counter=type_counter,
        energy_counter=energy_counter,
        valid_year_min=valid_year_min,
        valid_year_max=valid_year_max,
        invalid_year_count=invalid_year_count,
        post_scale_count=post_scale_count,
    )

    return {
        "native_rows": total_rows,
        "native_columns": len(native_columns),
        "canonical_columns": len(native_columns) + len(HELPER_COLUMNS),
        "row_difference_vs_excel": total_rows - EXCEL_XLSX_ROWS,
        "assessment_year_min": valid_year_min,
        "assessment_year_max": valid_year_max,
        "typeofrating_top_counts": type_counter.most_common(10),
    }


def print_summary(summary: dict[str, Any]) -> None:
    """Print terminal summary."""
    print("\nNative canonical extract v1 summary")
    print(f"Native rows: {summary['native_rows']:,}")
    print(f"Native columns: {summary['native_columns']:,}")
    print(f"Canonical parquet path: {OUTPUT_PARQUET}")
    print(f"Row difference vs Excel: {summary['row_difference_vs_excel']:,}")
    print(
        "Assessment year range: "
        f"{summary['assessment_year_min']} to {summary['assessment_year_max']}"
    )
    print("TypeofRating top counts:")
    if summary["typeofrating_top_counts"]:
        for value, count in summary["typeofrating_top_counts"]:
            print(f"- {value}: {count:,}")
    else:
        print("- TypeofRating column not found.")
    print(f"Notes path: {NOTES_FILE}")


def main() -> None:
    """Create native canonical parquet and audit outputs."""
    ensure_dirs()
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Native raw text file not found: {RAW_FILE}")
    check_outputs_absent()

    print(f"Native input: {RAW_FILE}")
    print(f"Output parquet: {OUTPUT_PARQUET}")
    summary = process_native_file()
    print_summary(summary)


if __name__ == "__main__":
    main()
