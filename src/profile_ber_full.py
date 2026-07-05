"""Stream a full profile of the SEAI BER Research Tool workbook.

The raw workbook is large, so this script deliberately avoids loading it into
pandas. It uses openpyxl in read-only mode, processes one worksheet row at a
time, and writes compact CSV summaries for dissertation data-audit work.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "BERPublicsearch (DATASET).xlsx"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

DEFAULT_SHEET_NAME = "BERPublicsearch"
EXPECTED_COLUMNS = 211
SAMPLE_ROWS = 10_000
PROGRESS_INTERVAL = 100_000
MISSING_LABEL = "<MISSING>"
COLUMN_NOT_FOUND_LABEL = "<COLUMN NOT FOUND>"

KEY_NUMERIC_COLUMNS = [
    "BerRating",
    "CO2Rating",
    "TotalPrimaryEnergyFact",
    "TotalCO2Emissions",
    "EPC",
    "CPC",
    "GroundFloorArea(sq m)",
    "Year_of_Construction",
    "UValueWall",
    "UValueRoof",
    "UValueFloor",
    "UValueWindow",
    "HSMainSystemEfficiency",
    "WHMainSystemEff",
    "PermeabilityTestResult",
]

KEY_CATEGORICAL_COLUMNS = [
    "CountyName",
    "DwellingTypeDescr",
    "TypeofRating",
    "EnergyRating",
    "MainSpaceHeatingFuel",
    "MainWaterHeatingFuel",
    "VentilationMethod",
    "PurposeOfRating",
]


@dataclass
class NumericStats:
    """Incremental summary for one numeric column."""

    column_name: str
    count: int = 0
    missing: int = 0
    invalid_non_numeric: int = 0
    total: float = 0.0
    min_value: float | None = None
    max_value: float | None = None

    def update(self, value: Any) -> None:
        """Update the summary with one streamed cell value."""
        if is_blank(value):
            self.missing += 1
            return

        number = parse_number(value)
        if number is None:
            self.invalid_non_numeric += 1
            return

        self.count += 1
        self.total += number
        self.min_value = number if self.min_value is None else min(self.min_value, number)
        self.max_value = number if self.max_value is None else max(self.max_value, number)

    @property
    def mean(self) -> float | None:
        """Return the arithmetic mean, if any numeric values were observed."""
        if self.count == 0:
            return None
        return self.total / self.count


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


def is_blank(value: Any) -> bool:
    """Treat None and whitespace-only strings as missing values."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def parse_number(value: Any) -> float | None:
    """Safely parse a numeric cell value without raising on text."""
    if is_blank(value) or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None

    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if text.endswith("%"):
            text = text[:-1].strip()
        try:
            number = float(text)
        except ValueError:
            return None
        return number if math.isfinite(number) else None

    return None


def safe_csv_value(value: Any) -> Any:
    """Convert streamed Excel values into CSV-safe scalar values."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    return value


def category_value(value: Any) -> str:
    """Return a safe category label for value-count outputs."""
    if is_blank(value):
        return MISSING_LABEL
    return str(safe_csv_value(value))


def percent(numerator: int, denominator: int) -> float | str:
    """Return a rounded percentage, or blank when the denominator is zero."""
    if denominator == 0:
        return ""
    return round((numerator / denominator) * 100, 6)


def normalize_header_row(header_row: tuple[Any, ...]) -> list[str]:
    """Create clean, unique column names from the worksheet header row."""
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


def ensure_output_dirs() -> None:
    """Create output directories used by the profiler."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def validate_raw_file(raw_file: Path) -> None:
    """Confirm the raw workbook exists before profiling."""
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw workbook not found: {raw_file}")
    if not raw_file.is_file():
        raise FileNotFoundError(f"Raw workbook path is not a file: {raw_file}")
    if raw_file.suffix.lower() not in {".xlsx", ".xlsm"}:
        raise ValueError("This streaming profiler expects an .xlsx or .xlsm workbook.")


def select_worksheet(workbook: Any, requested_sheet: str) -> Any:
    """Select the requested worksheet, falling back to the first sheet if needed."""
    if requested_sheet in workbook.sheetnames:
        return workbook[requested_sheet]

    fallback = workbook[workbook.sheetnames[0]]
    print(
        f"Warning: sheet '{requested_sheet}' not found. "
        f"Using first sheet '{fallback.title}' instead."
    )
    return fallback


def write_missingness_summary(
    path: Path,
    headers: list[str],
    missing_counts: list[int],
    non_missing_counts: list[int],
    total_data_rows: int,
) -> None:
    """Write full-column missingness and non-missing counts."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "column_position",
                "column_name",
                "total_data_rows",
                "missing_count",
                "non_missing_count",
                "missing_pct",
                "non_missing_pct",
            ]
        )
        for position, column_name in enumerate(headers, start=1):
            missing = missing_counts[position - 1]
            non_missing = non_missing_counts[position - 1]
            writer.writerow(
                [
                    position,
                    column_name,
                    total_data_rows,
                    missing,
                    non_missing,
                    percent(missing, total_data_rows),
                    percent(non_missing, total_data_rows),
                ]
            )


def write_numeric_summary(
    path: Path,
    numeric_stats: dict[str, NumericStats],
    found_columns: set[str],
    total_data_rows: int,
) -> None:
    """Write summaries for the requested key numeric variables."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "column_name",
                "found",
                "total_data_rows",
                "count",
                "missing",
                "invalid_non_numeric",
                "count_pct",
                "missing_pct",
                "min",
                "max",
                "mean",
            ]
        )

        for column_name in KEY_NUMERIC_COLUMNS:
            if column_name not in found_columns:
                writer.writerow(
                    [
                        column_name,
                        False,
                        total_data_rows,
                        0,
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )
                continue

            stats = numeric_stats[column_name]
            writer.writerow(
                [
                    column_name,
                    True,
                    total_data_rows,
                    stats.count,
                    stats.missing,
                    stats.invalid_non_numeric,
                    percent(stats.count, total_data_rows),
                    percent(stats.missing, total_data_rows),
                    stats.min_value if stats.min_value is not None else "",
                    stats.max_value if stats.max_value is not None else "",
                    stats.mean if stats.mean is not None else "",
                ]
            )


def write_category_counts(
    path: Path,
    category_counts: dict[str, Counter[str]],
    found_columns: set[str],
    total_data_rows: int,
) -> None:
    """Write value counts for the requested key categorical variables."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "column_name",
                "found",
                "value",
                "count",
                "percent_of_data_rows",
            ]
        )

        for column_name in KEY_CATEGORICAL_COLUMNS:
            if column_name not in found_columns:
                writer.writerow([column_name, False, COLUMN_NOT_FOUND_LABEL, 0, ""])
                continue

            for value, count in category_counts[column_name].most_common():
                writer.writerow(
                    [column_name, True, value, count, percent(count, total_data_rows)]
                )


def write_target_variable_summary(
    path: Path,
    numeric_stats: dict[str, NumericStats],
    category_counts: dict[str, Counter[str]],
    found_numeric_columns: set[str],
    found_categorical_columns: set[str],
    total_data_rows: int,
) -> None:
    """Write a compact summary for likely BER target variables."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "target_variable",
                "target_type",
                "value",
                "count",
                "missing",
                "invalid_non_numeric",
                "percent_of_data_rows",
                "min",
                "max",
                "mean",
            ]
        )

        if "EnergyRating" in found_categorical_columns:
            for value, count in category_counts["EnergyRating"].most_common():
                writer.writerow(
                    [
                        "EnergyRating",
                        "categorical_rating_band",
                        value,
                        count,
                        "",
                        "",
                        percent(count, total_data_rows),
                        "",
                        "",
                        "",
                    ]
                )
        else:
            writer.writerow(
                [
                    "EnergyRating",
                    "categorical_rating_band",
                    COLUMN_NOT_FOUND_LABEL,
                    0,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )

        if "BerRating" in found_numeric_columns:
            stats = numeric_stats["BerRating"]
            writer.writerow(
                [
                    "BerRating",
                    "continuous_ber_score",
                    "<numeric_summary>",
                    stats.count,
                    stats.missing,
                    stats.invalid_non_numeric,
                    percent(stats.count, total_data_rows),
                    stats.min_value if stats.min_value is not None else "",
                    stats.max_value if stats.max_value is not None else "",
                    stats.mean if stats.mean is not None else "",
                ]
            )
        else:
            writer.writerow(
                [
                    "BerRating",
                    "continuous_ber_score",
                    COLUMN_NOT_FOUND_LABEL,
                    0,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )


def write_profile_notes(
    path: Path,
    raw_file: Path,
    file_size_text: str,
    sheet_name: str,
    worksheet_max_row: int | None,
    worksheet_max_column: int | None,
    header_count: int,
    total_data_rows: int,
    sample_rows_written: int,
    missing_numeric_columns: list[str],
    missing_categorical_columns: list[str],
    output_paths: dict[str, Path],
) -> None:
    """Write run notes for the full profiling step."""
    numeric_missing_text = (
        ", ".join(missing_numeric_columns) if missing_numeric_columns else "none"
    )
    categorical_missing_text = (
        ", ".join(missing_categorical_columns) if missing_categorical_columns else "none"
    )

    output_lines = [
        f"- `{path.relative_to(PROJECT_ROOT)}`" for path in output_paths.values()
    ]

    notes = "\n".join(
        [
            "# Full BER Profile Notes",
            "",
            "## Context",
            "",
            (
                "This profile supports the MSc Business Analytics dissertation on "
                "retrofit prioritisation using the SEAI BER Research Tool dataset."
            ),
            "",
            "The raw workbook was read with `openpyxl` in read-only mode. The "
            "workbook was not modified, and no modelling was performed.",
            "",
            "## Run Summary",
            "",
            f"- Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Raw workbook: `{raw_file.relative_to(PROJECT_ROOT)}`",
            f"- File size: {file_size_text}",
            f"- Worksheet profiled: `{sheet_name}`",
            f"- Worksheet approx max rows: {worksheet_max_row or 'unknown'}",
            f"- Worksheet approx max columns: {worksheet_max_column or 'unknown'}",
            f"- Header column count: {header_count}",
            f"- Total non-empty data rows: {total_data_rows:,}",
            f"- Sample rows written: {sample_rows_written:,}",
            "",
            "## Data Handling Rules",
            "",
            "- A data row is counted only if at least one cell is non-empty.",
            "- `None` and whitespace-only strings are counted as missing.",
            "- Numeric summaries use parseable numeric values only.",
            "- Non-blank values that cannot be parsed as numbers are counted as "
            "`invalid_non_numeric` in numeric summaries.",
            "- Categorical value counts include an explicit `<MISSING>` category.",
            "",
            "## Requested Key Columns",
            "",
            f"- Missing requested numeric columns: {numeric_missing_text}",
            f"- Missing requested categorical columns: {categorical_missing_text}",
            "",
            "## Outputs",
            "",
            *output_lines,
            "",
            "## Next Steps",
            "",
            "- Review full missingness before choosing modelling-ready fields.",
            "- Check category levels for rare, ambiguous, or inconsistent labels.",
            "- Confirm whether the dissertation target should be `EnergyRating`, "
            "`BerRating`, or a derived retrofit-priority target before modelling.",
            "- Do not load the full Excel workbook into pandas without a memory-safe "
            "conversion plan.",
            "",
        ]
    )
    path.write_text(notes, encoding="utf-8")


def profile_workbook(
    raw_file: Path,
    requested_sheet: str = DEFAULT_SHEET_NAME,
    expected_columns: int = EXPECTED_COLUMNS,
    sample_rows: int = SAMPLE_ROWS,
    progress_interval: int = PROGRESS_INTERVAL,
    max_data_rows: int | None = None,
) -> dict[str, Any]:
    """Stream the workbook and write full-profile audit outputs."""
    validate_raw_file(raw_file)
    ensure_output_dirs()

    file_size_text = format_file_size(raw_file.stat().st_size)
    print(f"Raw workbook: {raw_file}")
    print(f"File exists: {raw_file.exists()}")
    print(f"File size: {file_size_text}")
    print("Opening workbook in read_only mode...")

    workbook = None
    try:
        workbook = load_workbook(
            filename=raw_file,
            read_only=True,
            data_only=True,
            keep_links=False,
        )
        print(f"Workbook sheets: {', '.join(workbook.sheetnames)}")

        worksheet = select_worksheet(workbook, requested_sheet)
        selected_sheet_name = worksheet.title
        worksheet_max_row = worksheet.max_row
        worksheet_max_column = worksheet.max_column
        print(f"Selected worksheet: {selected_sheet_name}")
        print(f"Approx worksheet rows: {worksheet_max_row or 'unknown'}")
        print(f"Approx worksheet columns: {worksheet_max_column or 'unknown'}")

        row_iterator = worksheet.iter_rows(values_only=True)
        try:
            header_row = next(row_iterator)
        except StopIteration as exc:
            raise ValueError("The selected worksheet is empty.") from exc

        headers = normalize_header_row(header_row)
        header_count = len(headers)
        print(f"Header columns found: {header_count}")
        if header_count == expected_columns:
            print(f"Column count confirmed: {header_count} columns.")
        else:
            print(
                f"Warning: expected {expected_columns} columns, "
                f"but found {header_count} header columns."
            )

        header_index = {column_name: index for index, column_name in enumerate(headers)}
        found_numeric_columns = set(KEY_NUMERIC_COLUMNS).intersection(header_index)
        found_categorical_columns = set(KEY_CATEGORICAL_COLUMNS).intersection(
            header_index
        )
        missing_numeric_columns = [
            column for column in KEY_NUMERIC_COLUMNS if column not in header_index
        ]
        missing_categorical_columns = [
            column for column in KEY_CATEGORICAL_COLUMNS if column not in header_index
        ]

        if missing_numeric_columns:
            print(f"Warning: missing numeric columns: {missing_numeric_columns}")
        if missing_categorical_columns:
            print(f"Warning: missing categorical columns: {missing_categorical_columns}")

        numeric_stats = {
            column_name: NumericStats(column_name)
            for column_name in KEY_NUMERIC_COLUMNS
            if column_name in header_index
        }
        category_counts = {
            column_name: Counter()
            for column_name in KEY_CATEGORICAL_COLUMNS
            if column_name in header_index
        }

        missing_counts = [0] * header_count
        non_missing_counts = [0] * header_count
        total_data_rows = 0
        sample_rows_written = 0
        sample_path = INTERIM_DIR / "ber_sample_10000.csv"

        print("Streaming worksheet rows...")
        with sample_path.open("w", newline="", encoding="utf-8") as sample_file:
            sample_writer = csv.writer(sample_file)
            sample_writer.writerow(headers)

            for worksheet_row_number, row in enumerate(row_iterator, start=2):
                values = normalize_data_row(row, header_count)
                blank_flags = [is_blank(value) for value in values]
                if all(blank_flags):
                    continue

                total_data_rows += 1

                if sample_rows_written < sample_rows:
                    sample_writer.writerow([safe_csv_value(value) for value in values])
                    sample_rows_written += 1

                for index, is_missing in enumerate(blank_flags):
                    if is_missing:
                        missing_counts[index] += 1
                    else:
                        non_missing_counts[index] += 1

                for column_name in found_numeric_columns:
                    numeric_stats[column_name].update(values[header_index[column_name]])

                for column_name in found_categorical_columns:
                    label = category_value(values[header_index[column_name]])
                    category_counts[column_name][label] += 1

                if total_data_rows % progress_interval == 0:
                    print(
                        f"Processed {total_data_rows:,} non-empty data rows "
                        f"(worksheet row {worksheet_row_number:,})..."
                    )

                if max_data_rows is not None and total_data_rows >= max_data_rows:
                    print(
                        f"Stopped early after {total_data_rows:,} data rows "
                        "because --max-data-rows was supplied."
                    )
                    break

    except InvalidFileException as exc:
        raise ValueError("openpyxl could not open the workbook as an Excel file.") from exc
    finally:
        if workbook is not None:
            workbook.close()

    output_paths = {
        "sample": sample_path,
        "missingness": TABLES_DIR / "full_missingness_summary.csv",
        "numeric": TABLES_DIR / "key_numeric_summary.csv",
        "categories": TABLES_DIR / "key_category_counts.csv",
        "target": TABLES_DIR / "target_variable_summary.csv",
        "notes": NOTES_DIR / "full_profile_notes.md",
    }

    write_missingness_summary(
        path=output_paths["missingness"],
        headers=headers,
        missing_counts=missing_counts,
        non_missing_counts=non_missing_counts,
        total_data_rows=total_data_rows,
    )
    write_numeric_summary(
        path=output_paths["numeric"],
        numeric_stats=numeric_stats,
        found_columns=found_numeric_columns,
        total_data_rows=total_data_rows,
    )
    write_category_counts(
        path=output_paths["categories"],
        category_counts=category_counts,
        found_columns=found_categorical_columns,
        total_data_rows=total_data_rows,
    )
    write_target_variable_summary(
        path=output_paths["target"],
        numeric_stats=numeric_stats,
        category_counts=category_counts,
        found_numeric_columns=found_numeric_columns,
        found_categorical_columns=found_categorical_columns,
        total_data_rows=total_data_rows,
    )
    write_profile_notes(
        path=output_paths["notes"],
        raw_file=raw_file,
        file_size_text=file_size_text,
        sheet_name=selected_sheet_name,
        worksheet_max_row=worksheet_max_row,
        worksheet_max_column=worksheet_max_column,
        header_count=header_count,
        total_data_rows=total_data_rows,
        sample_rows_written=sample_rows_written,
        missing_numeric_columns=missing_numeric_columns,
        missing_categorical_columns=missing_categorical_columns,
        output_paths=output_paths,
    )

    print("Profiling complete.")
    print(f"Total non-empty data rows: {total_data_rows:,}")
    print("Saved outputs:")
    for label, path in output_paths.items():
        print(f"- {label}: {path}")

    return {
        "raw_file": raw_file,
        "sheet_name": selected_sheet_name,
        "header_count": header_count,
        "total_data_rows": total_data_rows,
        "sample_rows_written": sample_rows_written,
        "output_paths": output_paths,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Stream a full profile of the SEAI BER Research Tool workbook."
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
        help="Worksheet name to profile.",
    )
    parser.add_argument(
        "--expected-columns",
        type=int,
        default=EXPECTED_COLUMNS,
        help="Expected number of header columns.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=SAMPLE_ROWS,
        help="Number of streamed data rows to save as a CSV sample.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=PROGRESS_INTERVAL,
        help="Print progress after this many non-empty data rows.",
    )
    parser.add_argument(
        "--max-data-rows",
        type=int,
        default=None,
        help="Optional development/testing limit. Omit for the full profile.",
    )
    return parser.parse_args()


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    profile_workbook(
        raw_file=resolve_project_path(args.raw_file),
        requested_sheet=args.sheet_name,
        expected_columns=args.expected_columns,
        sample_rows=args.sample_rows,
        progress_interval=args.progress_interval,
        max_data_rows=args.max_data_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
