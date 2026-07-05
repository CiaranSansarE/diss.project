"""Target and outlier audit for selected SEAI BER variables.

This script streams the large BER workbook with openpyxl in read-only mode,
extracts only dissertation-relevant target and predictor columns, and writes
audit outputs before any cleaning or modelling.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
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
EXPECTED_COLUMNS = 211
CHUNK_SIZE = 100_000
CSV_SAMPLE_ROWS = 50_000
PROGRESS_INTERVAL = 100_000
EXTREME_RECORD_LIMIT = 100

SELECTED_COLUMNS = [
    "CountyName",
    "DwellingTypeDescr",
    "Year_of_Construction",
    "TypeofRating",
    "EnergyRating",
    "BerRating",
    "CO2Rating",
    "GroundFloorArea(sq m)",
    "MainSpaceHeatingFuel",
    "MainWaterHeatingFuel",
    "HSMainSystemEfficiency",
    "WHMainSystemEff",
    "UValueWall",
    "UValueRoof",
    "UValueFloor",
    "UValueWindow",
    "VentilationMethod",
    "DateOfAssessment",
    "PurposeOfRating",
]

NUMERIC_COLUMNS = [
    "BerRating",
    "CO2Rating",
    "GroundFloorArea(sq m)",
    "Year_of_Construction",
    "HSMainSystemEfficiency",
    "WHMainSystemEff",
    "UValueWall",
    "UValueRoof",
    "UValueFloor",
    "UValueWindow",
]

CATEGORICAL_COLUMNS = [
    column for column in SELECTED_COLUMNS if column not in NUMERIC_COLUMNS
]

QUANTILES = [
    ("q_0_1_pct", 0.001),
    ("q_1_pct", 0.01),
    ("q_5_pct", 0.05),
    ("q_25_pct", 0.25),
    ("median", 0.50),
    ("q_75_pct", 0.75),
    ("q_95_pct", 0.95),
    ("q_99_pct", 0.99),
    ("q_99_9_pct", 0.999),
]


@dataclass
class NumericAccumulator:
    """Store exact numeric values and simple counters for one column."""

    column_name: str
    values: list[float] = field(default_factory=list)
    missing: int = 0
    invalid_non_numeric: int = 0
    total: float = 0.0
    min_value: float | None = None
    max_value: float | None = None

    def update(self, value: Any) -> float | None:
        """Parse and store one value, returning the numeric value if valid."""
        if is_blank(value):
            self.missing += 1
            return None

        number = parse_number(value)
        if number is None:
            self.invalid_non_numeric += 1
            return None

        self.values.append(number)
        self.total += number
        self.min_value = number if self.min_value is None else min(self.min_value, number)
        self.max_value = number if self.max_value is None else max(self.max_value, number)
        return number

    @property
    def count(self) -> int:
        """Number of parseable numeric observations."""
        return len(self.values)

    @property
    def mean(self) -> float | None:
        """Mean of parseable numeric observations."""
        if not self.values:
            return None
        return self.total / len(self.values)


@dataclass(frozen=True)
class OutlierRule:
    """One candidate cleaning-rule count to evaluate."""

    rule_id: str
    column_name: str
    condition: str
    evaluator: Callable[[float], bool]


@dataclass
class ExtremeTracker:
    """Keep top or bottom records without retaining every row."""

    output_name: str
    column_name: str
    largest: bool = True
    limit: int = EXTREME_RECORD_LIMIT
    predicate: Callable[[float], bool] | None = None
    heap: list[tuple[float, int, float, int, int, dict[str, Any]]] = field(
        default_factory=list
    )

    def update(
        self,
        value: float | None,
        sequence: int,
        worksheet_row_number: int,
        data_row_number: int,
        record: dict[str, Any],
    ) -> None:
        """Update the heap with a candidate extreme record."""
        if value is None:
            return
        if self.predicate is not None and not self.predicate(value):
            return

        score = value if self.largest else -value
        item = (score, sequence, value, worksheet_row_number, data_row_number, record)

        if len(self.heap) < self.limit:
            heapq.heappush(self.heap, item)
        elif score > self.heap[0][0]:
            heapq.heapreplace(self.heap, item)

    def sorted_records(self) -> list[tuple[float, int, int, dict[str, Any]]]:
        """Return records sorted in the human-readable extreme direction."""
        items = [
            (value, worksheet_row_number, data_row_number, record)
            for _, _, value, worksheet_row_number, data_row_number, record in self.heap
        ]
        return sorted(items, key=lambda item: item[0], reverse=self.largest)


OUTLIER_RULES = [
    OutlierRule("ber_rating_lt_0", "BerRating", "BerRating < 0", lambda x: x < 0),
    OutlierRule("ber_rating_gt_1000", "BerRating", "BerRating > 1000", lambda x: x > 1000),
    OutlierRule("ber_rating_gt_1500", "BerRating", "BerRating > 1500", lambda x: x > 1500),
    OutlierRule("co2_rating_lt_0", "CO2Rating", "CO2Rating < 0", lambda x: x < 0),
    OutlierRule("co2_rating_gt_200", "CO2Rating", "CO2Rating > 200", lambda x: x > 200),
    OutlierRule("co2_rating_gt_500", "CO2Rating", "CO2Rating > 500", lambda x: x > 500),
    OutlierRule(
        "floor_area_lte_0",
        "GroundFloorArea(sq m)",
        "GroundFloorArea(sq m) <= 0",
        lambda x: x <= 0,
    ),
    OutlierRule(
        "floor_area_gt_500",
        "GroundFloorArea(sq m)",
        "GroundFloorArea(sq m) > 500",
        lambda x: x > 500,
    ),
    OutlierRule(
        "floor_area_gt_1000",
        "GroundFloorArea(sq m)",
        "GroundFloorArea(sq m) > 1000",
        lambda x: x > 1000,
    ),
    OutlierRule(
        "year_of_construction_lt_1700",
        "Year_of_Construction",
        "Year_of_Construction < 1700",
        lambda x: x < 1700,
    ),
    OutlierRule(
        "year_of_construction_gt_2026",
        "Year_of_Construction",
        "Year_of_Construction > 2026",
        lambda x: x > 2026,
    ),
    OutlierRule(
        "hs_eff_lte_0",
        "HSMainSystemEfficiency",
        "HSMainSystemEfficiency <= 0",
        lambda x: x <= 0,
    ),
    OutlierRule(
        "hs_eff_gt_100",
        "HSMainSystemEfficiency",
        "HSMainSystemEfficiency > 100",
        lambda x: x > 100,
    ),
    OutlierRule(
        "hs_eff_gt_300",
        "HSMainSystemEfficiency",
        "HSMainSystemEfficiency > 300",
        lambda x: x > 300,
    ),
    OutlierRule(
        "wh_eff_lte_0",
        "WHMainSystemEff",
        "WHMainSystemEff <= 0",
        lambda x: x <= 0,
    ),
    OutlierRule(
        "wh_eff_gt_100",
        "WHMainSystemEff",
        "WHMainSystemEff > 100",
        lambda x: x > 100,
    ),
    OutlierRule(
        "wh_eff_gt_300",
        "WHMainSystemEff",
        "WHMainSystemEff > 300",
        lambda x: x > 300,
    ),
    OutlierRule("uvalue_wall_lt_0", "UValueWall", "UValueWall < 0", lambda x: x < 0),
    OutlierRule("uvalue_wall_gt_3", "UValueWall", "UValueWall > 3", lambda x: x > 3),
    OutlierRule("uvalue_roof_lt_0", "UValueRoof", "UValueRoof < 0", lambda x: x < 0),
    OutlierRule("uvalue_roof_gt_3", "UValueRoof", "UValueRoof > 3", lambda x: x > 3),
    OutlierRule("uvalue_floor_lt_0", "UValueFloor", "UValueFloor < 0", lambda x: x < 0),
    OutlierRule("uvalue_floor_gt_3", "UValueFloor", "UValueFloor > 3", lambda x: x > 3),
    OutlierRule("uvalue_window_lt_0", "UValueWindow", "UValueWindow < 0", lambda x: x < 0),
    OutlierRule("uvalue_window_gt_6", "UValueWindow", "UValueWindow > 6", lambda x: x > 6),
]


def format_file_size(size_bytes: int) -> str:
    """Return a human-readable file size string."""
    mib = size_bytes / (1024**2)
    gib = size_bytes / (1024**3)
    return f"{size_bytes:,} bytes ({mib:,.1f} MiB / {gib:,.2f} GiB)"


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a user-provided path relative to the project root if needed."""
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


def is_blank(value: Any) -> bool:
    """Treat None and whitespace-only strings as missing values."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def parse_number(value: Any) -> float | None:
    """Safely parse numeric values, returning None for blanks and text."""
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


def safe_output_value(value: Any) -> Any:
    """Convert Excel cell values into stable CSV/parquet-friendly scalars."""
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


def safe_csv_value(value: Any) -> Any:
    """Convert values for CSV extreme-record output."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    return value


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


def ensure_output_dirs() -> None:
    """Create output directories if they are missing."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def validate_raw_file(raw_file: Path) -> None:
    """Confirm that the raw workbook exists and is an openpyxl-readable file."""
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw workbook not found: {raw_file}")
    if not raw_file.is_file():
        raise FileNotFoundError(f"Raw workbook path is not a file: {raw_file}")
    if raw_file.suffix.lower() not in {".xlsx", ".xlsm"}:
        raise ValueError("This audit expects an .xlsx or .xlsm workbook.")


def select_worksheet(workbook: Any, requested_sheet: str) -> Any:
    """Select the requested worksheet, with a clear fallback if needed."""
    if requested_sheet in workbook.sheetnames:
        return workbook[requested_sheet]

    fallback = workbook[workbook.sheetnames[0]]
    print(
        f"Warning: sheet '{requested_sheet}' not found. "
        f"Using first sheet '{fallback.title}' instead."
    )
    return fallback


def prepare_selected_dataframe(rows: list[list[Any]]) -> pd.DataFrame:
    """Create a typed pandas DataFrame from one streamed selected-column chunk."""
    frame = pd.DataFrame(rows, columns=SELECTED_COLUMNS)

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["DateOfAssessment"] = pd.to_datetime(
        frame["DateOfAssessment"], errors="coerce"
    )

    for column in CATEGORICAL_COLUMNS:
        if column == "DateOfAssessment":
            continue
        frame[column] = frame[column].astype("string")

    return frame


def write_chunk_outputs(
    chunk_rows: list[list[Any]],
    parquet_path: Path,
    sample_csv_path: Path,
    parquet_writer: pq.ParquetWriter | None,
    sample_rows_written: int,
    sample_rows_limit: int,
) -> tuple[pq.ParquetWriter, int]:
    """Write one selected-data chunk to parquet and, if needed, to sample CSV."""
    frame = prepare_selected_dataframe(chunk_rows)
    table = pa.Table.from_pandas(frame, preserve_index=False)

    if parquet_writer is None:
        parquet_writer = pq.ParquetWriter(parquet_path, table.schema)
    parquet_writer.write_table(table)

    remaining_sample_rows = sample_rows_limit - sample_rows_written
    if remaining_sample_rows > 0:
        sample_frame = frame.head(remaining_sample_rows)
        sample_frame.to_csv(
            sample_csv_path,
            mode="a",
            header=sample_rows_written == 0,
            index=False,
            na_rep="",
        )
        sample_rows_written += len(sample_frame)

    return parquet_writer, sample_rows_written


def quantile_value(values: list[float], probability: float) -> float | str:
    """Calculate an exact quantile from retained numeric audit values."""
    if not values:
        return ""
    return float(np.quantile(values, probability))


def percent(numerator: int, denominator: int) -> float | str:
    """Return a rounded percentage, or blank when the denominator is zero."""
    if denominator == 0:
        return ""
    return round((numerator / denominator) * 100, 6)


def write_quantile_summary(
    path: Path,
    accumulators: dict[str, NumericAccumulator],
    total_rows: int,
) -> None:
    """Write requested distribution summaries for key numeric variables."""
    fieldnames = [
        "column_name",
        "total_rows",
        "count",
        "missing",
        "invalid_non_numeric",
        "min",
        "q_0_1_pct",
        "q_1_pct",
        "q_5_pct",
        "q_25_pct",
        "median",
        "mean",
        "q_75_pct",
        "q_95_pct",
        "q_99_pct",
        "q_99_9_pct",
        "max",
    ]

    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()

        for column_name in NUMERIC_COLUMNS:
            stats = accumulators[column_name]
            row = {
                "column_name": column_name,
                "total_rows": total_rows,
                "count": stats.count,
                "missing": stats.missing,
                "invalid_non_numeric": stats.invalid_non_numeric,
                "min": stats.min_value if stats.min_value is not None else "",
                "mean": stats.mean if stats.mean is not None else "",
                "max": stats.max_value if stats.max_value is not None else "",
            }
            for output_name, probability in QUANTILES:
                row[output_name] = quantile_value(stats.values, probability)
            writer.writerow(row)


def write_outlier_rule_counts(
    path: Path,
    rule_counts: dict[str, int],
    accumulators: dict[str, NumericAccumulator],
    total_rows: int,
) -> None:
    """Write counts for candidate outlier and implausibility rules."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "rule_id",
                "column_name",
                "condition",
                "count",
                "percent_of_total_rows",
                "percent_of_numeric_non_missing",
            ]
        )

        for rule in OUTLIER_RULES:
            count = rule_counts[rule.rule_id]
            numeric_count = accumulators[rule.column_name].count
            writer.writerow(
                [
                    rule.rule_id,
                    rule.column_name,
                    rule.condition,
                    count,
                    percent(count, total_rows),
                    percent(count, numeric_count),
                ]
            )


def write_extreme_records(path: Path, tracker: ExtremeTracker) -> None:
    """Write one extreme-record table with selected columns and row metadata."""
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(
            [
                "rank",
                "extreme_column",
                "extreme_value",
                "worksheet_row_number",
                "data_row_number",
                *SELECTED_COLUMNS,
            ]
        )

        for rank, (value, worksheet_row, data_row, record) in enumerate(
            tracker.sorted_records(),
            start=1,
        ):
            writer.writerow(
                [
                    rank,
                    tracker.column_name,
                    value,
                    worksheet_row,
                    data_row,
                    *[safe_csv_value(record.get(column)) for column in SELECTED_COLUMNS],
                ]
            )


def write_notes(
    path: Path,
    raw_file: Path,
    file_size_text: str,
    sheet_name: str,
    worksheet_max_row: int | None,
    worksheet_max_column: int | None,
    header_count: int,
    total_rows: int,
    selected_columns: list[str],
    output_paths: dict[str, Path],
    sample_rows_written: int,
    parquet_rows_written: int,
    max_data_rows: int | None,
) -> None:
    """Write run notes for the target and outlier audit."""
    selected_column_lines = [f"- `{column}`" for column in selected_columns]
    output_lines = [f"- `{display_path(output_path)}`" for output_path in output_paths.values()]
    limit_line = (
        f"- Development row limit: {max_data_rows:,}"
        if max_data_rows is not None
        else "- Development row limit: none"
    )

    notes = "\n".join(
        [
            "# Target Outlier Audit Notes",
            "",
            "## Context",
            "",
            (
                "This audit supports the MSc Business Analytics dissertation on "
                "Irish residential retrofit prioritisation using the SEAI BER "
                "Research Tool dataset."
            ),
            "",
            "The raw workbook was streamed with `openpyxl` in read-only mode. "
            "The raw file was not modified, and no modelling was performed.",
            "",
            "## Run Summary",
            "",
            f"- Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Raw workbook: `{display_path(raw_file)}`",
            f"- File size: {file_size_text}",
            f"- Worksheet: `{sheet_name}`",
            f"- Worksheet approx max rows: {worksheet_max_row or 'unknown'}",
            f"- Worksheet approx max columns: {worksheet_max_column or 'unknown'}",
            f"- Header column count: {header_count}",
            f"- Selected data rows streamed: {total_rows:,}",
            f"- Selected Parquet rows written: {parquet_rows_written:,}",
            f"- CSV sample rows written: {sample_rows_written:,}",
            limit_line,
            "",
            "## Selected Columns",
            "",
            *selected_column_lines,
            "",
            "## Handling Rules",
            "",
            "- Only the selected columns were extracted from the workbook.",
            "- `None` and whitespace-only strings were treated as missing.",
            "- Numeric summaries used parseable numeric values only.",
            "- Non-blank text in numeric columns was counted as "
            "`invalid_non_numeric`.",
            "- Extreme-record samples retain selected columns plus source row "
            "metadata.",
            "",
            "## Outputs",
            "",
            *output_lines,
            "",
            "## Next Steps",
            "",
            "- Review quantiles before setting any cleaning thresholds.",
            "- Inspect extreme-record samples to distinguish data errors from "
            "genuine unusual homes.",
            "- Record any exclusion or winsorisation decisions before modelling.",
            "",
        ]
    )
    path.write_text(notes, encoding="utf-8")


def build_extreme_trackers() -> dict[str, ExtremeTracker]:
    """Create all requested extreme-record trackers."""
    return {
        "ber_high": ExtremeTracker(
            output_name="extreme_records_ber_high.csv",
            column_name="BerRating",
            largest=True,
        ),
        "ber_low": ExtremeTracker(
            output_name="extreme_records_ber_low.csv",
            column_name="BerRating",
            largest=False,
        ),
        "co2_high": ExtremeTracker(
            output_name="extreme_records_co2_high.csv",
            column_name="CO2Rating",
            largest=True,
        ),
        "co2_low": ExtremeTracker(
            output_name="extreme_records_co2_low.csv",
            column_name="CO2Rating",
            largest=False,
        ),
        "floor_area_high": ExtremeTracker(
            output_name="extreme_records_floor_area_high.csv",
            column_name="GroundFloorArea(sq m)",
            largest=True,
        ),
        "future_years": ExtremeTracker(
            output_name="extreme_records_future_years.csv",
            column_name="Year_of_Construction",
            largest=True,
            predicate=lambda value: value > 2026,
        ),
    }


def audit_target_outliers(
    raw_file: Path,
    sheet_name: str = DEFAULT_SHEET_NAME,
    expected_columns: int = EXPECTED_COLUMNS,
    chunk_size: int = CHUNK_SIZE,
    sample_rows: int = CSV_SAMPLE_ROWS,
    progress_interval: int = PROGRESS_INTERVAL,
    max_data_rows: int | None = None,
) -> dict[str, Any]:
    """Stream selected BER fields and write target/outlier audit outputs."""
    validate_raw_file(raw_file)
    ensure_output_dirs()

    file_size_text = format_file_size(raw_file.stat().st_size)
    print(f"Raw workbook: {raw_file}")
    print(f"File exists: {raw_file.exists()}")
    print(f"File size: {file_size_text}")
    print("Opening workbook in read_only mode...")

    output_paths = {
        "selected_parquet": INTERIM_DIR / "ber_selected_audit.parquet",
        "selected_csv_sample": INTERIM_DIR / "ber_selected_audit_sample_50000.csv",
        "quantiles": TABLES_DIR / "target_quantile_summary.csv",
        "outlier_counts": TABLES_DIR / "outlier_rule_counts.csv",
        "ber_high": TABLES_DIR / "extreme_records_ber_high.csv",
        "ber_low": TABLES_DIR / "extreme_records_ber_low.csv",
        "co2_high": TABLES_DIR / "extreme_records_co2_high.csv",
        "co2_low": TABLES_DIR / "extreme_records_co2_low.csv",
        "floor_area_high": TABLES_DIR / "extreme_records_floor_area_high.csv",
        "future_years": TABLES_DIR / "extreme_records_future_years.csv",
        "notes": NOTES_DIR / "target_outlier_audit_notes.md",
    }

    # Re-running the audit should replace prior derived outputs, never the raw file.
    for output_path in [
        output_paths["selected_parquet"],
        output_paths["selected_csv_sample"],
    ]:
        if output_path.exists():
            output_path.unlink()

    numeric_accumulators = {
        column_name: NumericAccumulator(column_name) for column_name in NUMERIC_COLUMNS
    }
    outlier_rule_counts = {rule.rule_id: 0 for rule in OUTLIER_RULES}
    outlier_rules_by_column: dict[str, list[OutlierRule]] = {}
    for rule in OUTLIER_RULES:
        outlier_rules_by_column.setdefault(rule.column_name, []).append(rule)

    extreme_trackers = build_extreme_trackers()
    tracker_groups_by_column: dict[str, list[ExtremeTracker]] = {}
    for tracker in extreme_trackers.values():
        tracker_groups_by_column.setdefault(tracker.column_name, []).append(tracker)

    workbook = None
    parquet_writer: pq.ParquetWriter | None = None
    chunk_rows: list[list[Any]] = []
    total_rows = 0
    sample_rows_written = 0
    parquet_rows_written = 0

    try:
        workbook = load_workbook(
            filename=raw_file,
            read_only=True,
            data_only=True,
            keep_links=False,
        )
        print(f"Workbook sheets: {', '.join(workbook.sheetnames)}")

        worksheet = select_worksheet(workbook, sheet_name)
        selected_sheet_name = worksheet.title
        worksheet_max_row = worksheet.max_row
        worksheet_max_column = worksheet.max_column
        print(f"Selected worksheet: {selected_sheet_name}")
        print(f"Approx worksheet rows: {worksheet_max_row or 'unknown'}")
        print(f"Approx worksheet columns: {worksheet_max_column or 'unknown'}")

        header_row = next(worksheet.iter_rows(max_row=1, values_only=True), None)
        if header_row is None:
            raise ValueError("The selected worksheet is empty.")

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
        missing_selected_columns = [
            column_name for column_name in SELECTED_COLUMNS if column_name not in header_index
        ]
        if missing_selected_columns:
            raise ValueError(
                "The worksheet is missing required selected columns: "
                + ", ".join(missing_selected_columns)
            )

        selected_indices = [header_index[column_name] for column_name in SELECTED_COLUMNS]
        selected_position = {
            column_name: position for position, column_name in enumerate(SELECTED_COLUMNS)
        }
        max_selected_col = max(selected_indices) + 1
        print(f"Extracting {len(SELECTED_COLUMNS)} selected columns.")
        print(f"Streaming rows with max_col={max_selected_col} for efficiency.")

        for worksheet_row_number, row in enumerate(
            worksheet.iter_rows(min_row=2, max_col=max_selected_col, values_only=True),
            start=2,
        ):
            selected_values = [
                safe_output_value(row[index]) if index < len(row) else pd.NA
                for index in selected_indices
            ]

            if all(is_blank(value) for value in selected_values):
                continue

            total_rows += 1
            record = dict(zip(SELECTED_COLUMNS, selected_values))
            parsed_numeric: dict[str, float | None] = {}

            for column_name in NUMERIC_COLUMNS:
                value = selected_values[selected_position[column_name]]
                number = numeric_accumulators[column_name].update(value)
                parsed_numeric[column_name] = number

                if number is not None:
                    for rule in outlier_rules_by_column.get(column_name, []):
                        if rule.evaluator(number):
                            outlier_rule_counts[rule.rule_id] += 1

                    for tracker in tracker_groups_by_column.get(column_name, []):
                        tracker.update(
                            value=number,
                            sequence=total_rows,
                            worksheet_row_number=worksheet_row_number,
                            data_row_number=total_rows,
                            record=record.copy(),
                        )

            chunk_rows.append(selected_values)

            if len(chunk_rows) >= chunk_size:
                parquet_writer, sample_rows_written = write_chunk_outputs(
                    chunk_rows=chunk_rows,
                    parquet_path=output_paths["selected_parquet"],
                    sample_csv_path=output_paths["selected_csv_sample"],
                    parquet_writer=parquet_writer,
                    sample_rows_written=sample_rows_written,
                    sample_rows_limit=sample_rows,
                )
                parquet_rows_written += len(chunk_rows)
                chunk_rows.clear()

            if total_rows % progress_interval == 0:
                print(
                    f"Processed {total_rows:,} selected data rows "
                    f"(worksheet row {worksheet_row_number:,})..."
                )

            if max_data_rows is not None and total_rows >= max_data_rows:
                print(
                    f"Stopped early after {total_rows:,} selected rows "
                    "because --max-data-rows was supplied."
                )
                break

        if chunk_rows:
            parquet_writer, sample_rows_written = write_chunk_outputs(
                chunk_rows=chunk_rows,
                parquet_path=output_paths["selected_parquet"],
                sample_csv_path=output_paths["selected_csv_sample"],
                parquet_writer=parquet_writer,
                sample_rows_written=sample_rows_written,
                sample_rows_limit=sample_rows,
            )
            parquet_rows_written += len(chunk_rows)
            chunk_rows.clear()

        if parquet_writer is None:
            # Create empty outputs with the expected schema if no data rows exist.
            parquet_writer, sample_rows_written = write_chunk_outputs(
                chunk_rows=[],
                parquet_path=output_paths["selected_parquet"],
                sample_csv_path=output_paths["selected_csv_sample"],
                parquet_writer=parquet_writer,
                sample_rows_written=sample_rows_written,
                sample_rows_limit=sample_rows,
            )

    except InvalidFileException as exc:
        raise ValueError("openpyxl could not open the workbook as an Excel file.") from exc
    finally:
        if parquet_writer is not None:
            parquet_writer.close()
        if workbook is not None:
            workbook.close()

    write_quantile_summary(
        path=output_paths["quantiles"],
        accumulators=numeric_accumulators,
        total_rows=total_rows,
    )
    write_outlier_rule_counts(
        path=output_paths["outlier_counts"],
        rule_counts=outlier_rule_counts,
        accumulators=numeric_accumulators,
        total_rows=total_rows,
    )
    for tracker_key, tracker in extreme_trackers.items():
        write_extreme_records(output_paths[tracker_key], tracker)

    write_notes(
        path=output_paths["notes"],
        raw_file=raw_file,
        file_size_text=file_size_text,
        sheet_name=selected_sheet_name,
        worksheet_max_row=worksheet_max_row,
        worksheet_max_column=worksheet_max_column,
        header_count=header_count,
        total_rows=total_rows,
        selected_columns=SELECTED_COLUMNS,
        output_paths=output_paths,
        sample_rows_written=sample_rows_written,
        parquet_rows_written=parquet_rows_written,
        max_data_rows=max_data_rows,
    )

    print("Target and outlier audit complete.")
    print(f"Selected data rows streamed: {total_rows:,}")
    print(f"Selected Parquet rows written: {parquet_rows_written:,}")
    print(f"CSV sample rows written: {sample_rows_written:,}")
    print("Saved outputs:")
    for label, output_path in output_paths.items():
        print(f"- {label}: {output_path}")

    return {
        "raw_file": raw_file,
        "sheet_name": selected_sheet_name,
        "header_count": header_count,
        "total_rows": total_rows,
        "parquet_rows_written": parquet_rows_written,
        "sample_rows_written": sample_rows_written,
        "output_paths": output_paths,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Stream selected BER target and predictor columns for outlier audit."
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
        help="Worksheet name to audit.",
    )
    parser.add_argument(
        "--expected-columns",
        type=int,
        default=EXPECTED_COLUMNS,
        help="Expected number of workbook header columns.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=CHUNK_SIZE,
        help="Selected rows per pandas DataFrame/parquet write chunk.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=CSV_SAMPLE_ROWS,
        help="Number of selected rows to save in the CSV sample.",
    )
    parser.add_argument(
        "--progress-interval",
        type=int,
        default=PROGRESS_INTERVAL,
        help="Print progress after this many selected data rows.",
    )
    parser.add_argument(
        "--max-data-rows",
        type=int,
        default=None,
        help="Optional development/testing limit. Omit for the full audit.",
    )
    return parser.parse_args()


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    audit_target_outliers(
        raw_file=resolve_project_path(args.raw_file),
        sheet_name=args.sheet_name,
        expected_columns=args.expected_columns,
        chunk_size=args.chunk_size,
        sample_rows=args.sample_rows,
        progress_interval=args.progress_interval,
        max_data_rows=args.max_data_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
