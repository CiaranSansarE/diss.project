"""Create a canonical all-column Parquet extract from the raw BER workbook.

This is a data-engineering step only. It streams the raw Excel workbook with
openpyxl in read-only mode, writes all raw columns to a chunked Parquet file,
adds date helper fields for later temporal checks, and leaves the raw workbook
unchanged.
"""

from __future__ import annotations

import argparse
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "BERPublicsearch (DATASET).xlsx"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

DEFAULT_SHEET_NAME = "BERPublicsearch"
EXPECTED_RAW_COLUMNS = 211
CHUNK_SIZE = 50_000
PROGRESS_INTERVAL = 100_000
PREVIEW_ROWS = 1_000
BER_SCALE_CHANGE_DATE = pd.Timestamp("2026-05-24")

CANONICAL_PARQUET = INTERIM_DIR / "ber_canonical_all_columns.parquet"
PREVIEW_CSV = INTERIM_DIR / "ber_canonical_preview_1000.csv"
COLUMN_MAPPING_CSV = TABLES_DIR / "canonical_column_mapping.csv"
COMPLETENESS_CSV = TABLES_DIR / "canonical_completeness_summary.csv"
NOTES_PATH = NOTES_DIR / "canonical_extract_notes.md"

DATE_HELPER_COLUMNS = [
    "DateOfAssessment_raw",
    "DateOfAssessment_parsed",
    "assessment_year",
    "flag_assessment_year_invalid",
    "flag_after_ber_scale_change",
]


def format_file_size(size_bytes: int) -> str:
    """Return a human-readable file size string."""
    mib = size_bytes / (1024**2)
    gib = size_bytes / (1024**3)
    return f"{size_bytes:,} bytes ({mib:,.1f} MiB / {gib:,.2f} GiB)"


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root when needed."""
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def display_path(path: Path) -> str:
    """Return a compact project-relative path when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def ensure_output_dirs() -> None:
    """Create directories used by the canonical extraction outputs."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def validate_raw_file(raw_file: Path) -> None:
    """Confirm the raw workbook exists and can be read by openpyxl."""
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw workbook not found: {raw_file}")
    if not raw_file.is_file():
        raise FileNotFoundError(f"Raw workbook path is not a file: {raw_file}")
    if raw_file.suffix.lower() not in {".xlsx", ".xlsm"}:
        raise ValueError("This extractor expects an .xlsx or .xlsm workbook.")


def is_blank(value: Any) -> bool:
    """Treat None and whitespace-only strings as missing values."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def safe_cell_value(value: Any) -> Any:
    """Convert openpyxl values into stable scalar values for pandas/Parquet."""
    if value is None:
        return pd.NA
    if isinstance(value, str):
        text = value.strip()
        return text if text else pd.NA
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    return value


def normalize_header_row(header_row: tuple[Any, ...]) -> list[str]:
    """Create clean, unique names from the workbook header row."""
    headers: list[str] = []
    seen: dict[str, int] = {}

    for position, value in enumerate(header_row, start=1):
        if is_blank(value):
            base_name = f"unnamed_column_{position}"
        else:
            base_name = str(value).strip()

        seen[base_name] = seen.get(base_name, 0) + 1
        if seen[base_name] == 1:
            headers.append(base_name)
        else:
            headers.append(f"{base_name}__{seen[base_name]}")

    return headers


def normalize_data_row(row: tuple[Any, ...], expected_length: int) -> list[Any]:
    """Pad or trim a streamed row so it aligns with the header length."""
    values = list(row[:expected_length])
    if len(values) < expected_length:
        values.extend([None] * (expected_length - len(values)))
    return values


def snake_case(column_name: str) -> str:
    """Create a conservative snake_case version of a raw column name."""
    name = column_name.strip()
    name = re.sub(r"[^0-9A-Za-z]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_").lower()


def create_column_mapping(output_columns: list[str]) -> pd.DataFrame:
    """Create the canonical column mapping table for raw and helper fields."""
    return pd.DataFrame(
        {
            "original_column_name": output_columns,
            "snake_case_column_name": [snake_case(column) for column in output_columns],
            "column_position": range(1, len(output_columns) + 1),
        }
    )


def prepare_date_strings(date_values: pd.Series) -> pd.Series:
    """Return whitespace-normalised BER-style date strings."""
    if pd.api.types.is_datetime64_any_dtype(date_values):
        raw_date_string = date_values.dt.strftime("%b %d %Y %I:%M%p").astype("string")
    else:
        raw_date_string = date_values.astype("string")
        datetime_mask = date_values.map(lambda value: isinstance(value, (datetime, date)))
        if datetime_mask.any():
            raw_date_string.loc[datetime_mask] = pd.to_datetime(
                date_values.loc[datetime_mask],
                errors="coerce",
            ).dt.strftime("%b %d %Y %I:%M%p")

    cleaned = raw_date_string.str.replace(r"\s+", " ", regex=True).str.strip()
    return cleaned.mask(
        cleaned.isna()
        | cleaned.eq("")
        | cleaned.str.lower().isin({"nat", "nan", "none", "<na>"})
    )


def add_date_helper_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Add assessment-date helper fields for temporal modelling checks."""
    if "DateOfAssessment" not in frame.columns:
        frame["DateOfAssessment_raw"] = pd.NA
        frame["DateOfAssessment_parsed"] = pd.NaT
    else:
        frame["DateOfAssessment_raw"] = prepare_date_strings(frame["DateOfAssessment"])
        frame["DateOfAssessment_parsed"] = pd.to_datetime(
            frame["DateOfAssessment_raw"],
            format="%b %d %Y %I:%M%p",
            errors="coerce",
        )

    frame["assessment_year"] = frame["DateOfAssessment_parsed"].dt.year.astype("Int64")
    frame["flag_assessment_year_invalid"] = (
        frame["DateOfAssessment_parsed"].isna()
        | frame["assessment_year"].lt(2009).fillna(False)
        | frame["assessment_year"].gt(2026).fillna(False)
    )
    frame["flag_after_ber_scale_change"] = (
        frame["DateOfAssessment_parsed"].gt(BER_SCALE_CHANGE_DATE).fillna(False)
    )
    return frame


def dataframe_from_chunk(rows: list[list[Any]], raw_headers: list[str]) -> pd.DataFrame:
    """Build one Parquet-ready chunk from streamed raw rows."""
    frame = pd.DataFrame(rows, columns=raw_headers)
    frame = add_date_helper_fields(frame)

    # Store raw workbook columns as nullable strings so every chunk has a stable
    # schema, even when a mostly-empty column is all-null in an early chunk and
    # populated later. Modelling scripts should coerce selected columns later.
    for column in raw_headers:
        frame[column] = frame[column].astype("string")

    return frame


def write_chunk(
    rows: list[list[Any]],
    raw_headers: list[str],
    parquet_path: Path,
    parquet_writer: pq.ParquetWriter | None,
) -> pq.ParquetWriter:
    """Write one chunk to Parquet and return the active writer."""
    frame = dataframe_from_chunk(rows, raw_headers)
    table = pa.Table.from_pandas(frame, preserve_index=False)

    if parquet_writer is None:
        parquet_writer = pq.ParquetWriter(parquet_path, table.schema)
    parquet_writer.write_table(table)
    return parquet_writer


def update_completeness_counts(
    values: list[Any],
    missing_counts: list[int],
    non_missing_counts: list[int],
) -> None:
    """Update raw-column completeness counters for one non-empty row."""
    for index, value in enumerate(values):
        if is_blank(value):
            missing_counts[index] += 1
        else:
            non_missing_counts[index] += 1


def write_completeness_summary(
    path: Path,
    raw_headers: list[str],
    missing_counts: list[int],
    non_missing_counts: list[int],
    total_rows: int,
) -> None:
    """Write simple completeness information for every raw column."""
    rows = []
    for column_name, missing, non_missing in zip(
        raw_headers, missing_counts, non_missing_counts
    ):
        missing_percent = (missing / total_rows * 100) if total_rows else 0.0
        rows.append(
            {
                "column_name": column_name,
                "non_missing_count": non_missing,
                "missing_count": missing,
                "missing_percent": round(missing_percent, 6),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_preview_csv(parquet_path: Path, preview_path: Path, preview_rows: int) -> int:
    """Save a small preview sample from the canonical Parquet file."""
    parquet_file = pq.ParquetFile(parquet_path)
    preview_batches = []
    rows_remaining = preview_rows

    for batch in parquet_file.iter_batches(batch_size=preview_rows):
        if rows_remaining <= 0:
            break
        batch_table = pa.Table.from_batches([batch])
        preview_batches.append(batch_table.slice(0, rows_remaining))
        rows_remaining -= min(batch_table.num_rows, rows_remaining)

    if preview_batches:
        preview = pa.concat_tables(preview_batches).to_pandas()
    else:
        preview = pd.DataFrame()

    preview.to_csv(preview_path, index=False)
    return len(preview)


def write_notes(
    path: Path,
    raw_file: Path,
    parquet_path: Path,
    file_size_text: str,
    sheet_name: str,
    raw_column_count: int,
    output_column_count: int,
    rows_written: int,
    chunk_size: int,
    preview_rows_written: int,
) -> None:
    """Write notes describing the canonical extract."""
    notes = "\n".join(
        [
            "# Canonical Extract Notes",
            "",
            "## Extraction Summary",
            "",
            f"- Extraction date/time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Raw input path: `{display_path(raw_file)}`",
            f"- Output parquet path: `{display_path(parquet_path)}`",
            f"- Raw workbook file size: {file_size_text}",
            f"- Sheet name: `{sheet_name}`",
            f"- Number of raw columns: {raw_column_count}",
            f"- Number of output columns: {output_column_count}",
            f"- Number of rows written: {rows_written:,}",
            f"- Chunk size: {chunk_size:,}",
            f"- Preview rows written: {preview_rows_written:,}",
            "",
            "## Reason For Creating This Extract",
            "",
            "The earlier cleaned v1 dataset was built from a narrow selected extract. "
            "This canonical Parquet extract preserves all 211 raw workbook columns "
            "so future EDA, cleaning, modelling, SHAP, clustering, and sensitivity "
            "analysis are not locked into the earlier pre-EDA column set.",
            "",
            "This file is a derived analysis copy. The raw Excel workbook remains "
            "unchanged and should continue to be treated as the source of record.",
            "",
            "Feature selection will happen later. Not all 211 raw columns will be "
            "used for modelling, especially because detailed BER technical inputs "
            "need careful treatment to avoid target-leakage or tautological "
            "prediction of BER/CO2 outputs.",
            "",
            "Raw workbook columns are stored as nullable strings in the canonical "
            "Parquet file for chunk-to-chunk schema stability. Later cleaning, EDA, "
            "and modelling scripts should explicitly coerce selected variables to "
            "numeric, datetime, or categorical types as needed.",
            "",
            "## Helper Fields Added",
            "",
            "- `DateOfAssessment_raw`: whitespace-normalised date string.",
            "- `DateOfAssessment_parsed`: strict parsed assessment date.",
            "- `assessment_year`: year extracted from the parsed assessment date.",
            "- `flag_assessment_year_invalid`: true where the assessment date is "
            "missing/unparseable, before 2009, or after 2026.",
            "- `flag_after_ber_scale_change`: true where the parsed assessment date "
            "is after 2026-05-24.",
            "",
        ]
    )
    path.write_text(notes, encoding="utf-8")


def create_canonical_extract(
    raw_file: Path,
    sheet_name: str = DEFAULT_SHEET_NAME,
    expected_columns: int = EXPECTED_RAW_COLUMNS,
    chunk_size: int = CHUNK_SIZE,
    progress_interval: int = PROGRESS_INTERVAL,
    preview_rows: int = PREVIEW_ROWS,
    max_data_rows: int | None = None,
) -> dict[str, Any]:
    """Stream the raw workbook and write the canonical all-column extract."""
    validate_raw_file(raw_file)
    ensure_output_dirs()

    file_size_text = format_file_size(raw_file.stat().st_size)
    print(f"Raw workbook: {raw_file}")
    print(f"File exists: {raw_file.exists()}")
    print(f"File size: {file_size_text}")
    print("Opening workbook in read_only mode...")

    output_paths = {
        "canonical_parquet": CANONICAL_PARQUET,
        "preview_csv": PREVIEW_CSV,
        "column_mapping": COLUMN_MAPPING_CSV,
        "completeness": COMPLETENESS_CSV,
        "notes": NOTES_PATH,
    }

    # Remove only derived outputs from previous runs; never touch the raw file.
    for path in output_paths.values():
        if path.exists():
            path.unlink()

    workbook = None
    parquet_writer: pq.ParquetWriter | None = None
    chunk_rows: list[list[Any]] = []
    total_rows = 0
    raw_headers: list[str] = []
    sheet_title = sheet_name
    worksheet_max_row: int | None = None
    worksheet_max_column: int | None = None

    try:
        workbook = load_workbook(
            filename=raw_file,
            read_only=True,
            data_only=True,
            keep_links=False,
        )
        if sheet_name not in workbook.sheetnames:
            raise ValueError(
                f"Sheet '{sheet_name}' not found. Available sheets: "
                + ", ".join(workbook.sheetnames)
            )

        worksheet = workbook[sheet_name]
        sheet_title = worksheet.title
        worksheet_max_row = worksheet.max_row
        worksheet_max_column = worksheet.max_column
        print(f"Selected worksheet: {sheet_title}")
        print(f"Approx worksheet rows: {worksheet_max_row or 'unknown'}")
        print(f"Approx worksheet columns: {worksheet_max_column or 'unknown'}")

        row_iterator = worksheet.iter_rows(values_only=True)
        try:
            header_row = next(row_iterator)
        except StopIteration as exc:
            raise ValueError("The selected worksheet is empty.") from exc

        raw_headers = normalize_header_row(header_row)
        raw_column_count = len(raw_headers)
        print(f"Raw header columns found: {raw_column_count}")
        if raw_column_count == expected_columns:
            print(f"Column count confirmed: {raw_column_count} raw columns.")
        else:
            print(
                f"Warning: expected {expected_columns} raw columns, "
                f"but found {raw_column_count}."
            )

        output_columns = [*raw_headers, *DATE_HELPER_COLUMNS]
        create_column_mapping(output_columns).to_csv(COLUMN_MAPPING_CSV, index=False)

        missing_counts = [0] * raw_column_count
        non_missing_counts = [0] * raw_column_count

        print("Streaming non-empty data rows...")
        for worksheet_row_number, row in enumerate(row_iterator, start=2):
            raw_values = normalize_data_row(row, raw_column_count)
            if all(is_blank(value) for value in raw_values):
                continue

            total_rows += 1
            update_completeness_counts(
                values=raw_values,
                missing_counts=missing_counts,
                non_missing_counts=non_missing_counts,
            )
            chunk_rows.append([safe_cell_value(value) for value in raw_values])

            if len(chunk_rows) >= chunk_size:
                parquet_writer = write_chunk(
                    rows=chunk_rows,
                    raw_headers=raw_headers,
                    parquet_path=CANONICAL_PARQUET,
                    parquet_writer=parquet_writer,
                )
                chunk_rows.clear()

            if total_rows % progress_interval == 0:
                print(
                    f"Processed {total_rows:,} non-empty rows "
                    f"(worksheet row {worksheet_row_number:,})..."
                )

            if max_data_rows is not None and total_rows >= max_data_rows:
                print(
                    f"Stopped early after {total_rows:,} rows because "
                    "--max-data-rows was supplied."
                )
                break

        if chunk_rows:
            parquet_writer = write_chunk(
                rows=chunk_rows,
                raw_headers=raw_headers,
                parquet_path=CANONICAL_PARQUET,
                parquet_writer=parquet_writer,
            )
            chunk_rows.clear()

    except InvalidFileException as exc:
        raise ValueError("openpyxl could not open the workbook as an Excel file.") from exc
    finally:
        if parquet_writer is not None:
            parquet_writer.close()
        if workbook is not None:
            workbook.close()

    if total_rows == 0:
        raise ValueError("No non-empty data rows were written to the canonical extract.")

    write_completeness_summary(
        path=COMPLETENESS_CSV,
        raw_headers=raw_headers,
        missing_counts=missing_counts,
        non_missing_counts=non_missing_counts,
        total_rows=total_rows,
    )
    preview_rows_written = write_preview_csv(
        parquet_path=CANONICAL_PARQUET,
        preview_path=PREVIEW_CSV,
        preview_rows=preview_rows,
    )
    write_notes(
        path=NOTES_PATH,
        raw_file=raw_file,
        parquet_path=CANONICAL_PARQUET,
        file_size_text=file_size_text,
        sheet_name=sheet_title,
        raw_column_count=len(raw_headers),
        output_column_count=len(raw_headers) + len(DATE_HELPER_COLUMNS),
        rows_written=total_rows,
        chunk_size=chunk_size,
        preview_rows_written=preview_rows_written,
    )

    output_file_size = format_file_size(CANONICAL_PARQUET.stat().st_size)
    print("Canonical extract complete.")
    print(f"Total rows written: {total_rows:,}")
    print(f"Total raw columns written: {len(raw_headers):,}")
    print(f"Total output columns written: {len(raw_headers) + len(DATE_HELPER_COLUMNS):,}")
    print(f"Output file size: {output_file_size}")
    print(f"Notes file: {NOTES_PATH}")
    print(f"Completeness summary: {COMPLETENESS_CSV}")

    return {
        "rows_written": total_rows,
        "raw_columns": len(raw_headers),
        "output_columns": len(raw_headers) + len(DATE_HELPER_COLUMNS),
        "output_paths": output_paths,
        "worksheet_max_row": worksheet_max_row,
        "worksheet_max_column": worksheet_max_column,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create a canonical all-column Parquet extract from the raw BER workbook."
    )
    parser.add_argument(
        "--raw-file",
        type=str,
        default=str(RAW_FILE),
        help="Path to the raw BER Excel workbook.",
    )
    parser.add_argument(
        "--sheet-name",
        type=str,
        default=DEFAULT_SHEET_NAME,
        help="Worksheet name to extract.",
    )
    parser.add_argument(
        "--expected-columns",
        type=int,
        default=EXPECTED_RAW_COLUMNS,
        help="Expected number of raw workbook columns.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help="Number of non-empty rows per Parquet write chunk.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=PROGRESS_INTERVAL,
        help="Print progress after this many non-empty rows.",
    )
    parser.add_argument(
        "--preview-rows",
        type=int,
        default=PREVIEW_ROWS,
        help="Number of rows to save in the preview CSV.",
    )
    parser.add_argument(
        "--max-data-rows",
        type=int,
        default=None,
        help="Optional development/testing limit. Omit for the full extract.",
    )
    return parser.parse_args()


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    create_canonical_extract(
        raw_file=resolve_project_path(args.raw_file),
        sheet_name=args.sheet_name,
        expected_columns=args.expected_columns,
        chunk_size=args.chunk_size,
        progress_interval=args.progress_interval,
        preview_rows=args.preview_rows,
        max_data_rows=args.max_data_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
