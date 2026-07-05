"""Safe first-pass audit for the SEAI BER public search workbook.

This module intentionally avoids loading the full workbook. It reads workbook
metadata with openpyxl in read-only mode for .xlsx files, then samples only the
first 1,000 rows from the first usable sheet.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

SAMPLE_ROWS = 1_000
SUPPORTED_SUFFIXES = {".xlsx", ".xlsm", ".xls"}

# The project brief includes a space after "BER"; the local file currently
# does not. Check both names, plus .xls variants, before using a broader search.
DEFAULT_WORKBOOK_NAMES = (
    "BER Publicsearch (DATASET).xlsx",
    "BERPublicsearch (DATASET).xlsx",
    "BER Publicsearch (DATASET).xls",
    "BERPublicsearch (DATASET).xls",
)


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


def find_default_workbook() -> Path:
    """Find the BER workbook without assuming one exact spelling."""
    checked_paths = [RAW_DIR / name for name in DEFAULT_WORKBOOK_NAMES]

    for path in checked_paths:
        if path.exists() and path.is_file():
            return path

    # Fallback: look for a BER dataset Excel file in data/raw.
    fallback_matches = sorted(
        path
        for path in RAW_DIR.glob("*.xls*")
        if path.suffix.lower() in SUPPORTED_SUFFIXES
        and "ber" in path.name.lower()
        and "dataset" in path.name.lower()
    )
    if fallback_matches:
        return fallback_matches[0]

    tried = "\n".join(f"- {path}" for path in checked_paths)
    raise FileNotFoundError(
        "Could not find the BER workbook in data/raw. Checked:\n" + tried
    )


def resolve_workbook_path(raw_file: str | Path | None = None) -> Path:
    """Resolve and validate the raw workbook path."""
    workbook_path = resolve_project_path(raw_file) if raw_file else find_default_workbook()

    if not workbook_path.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook_path}")
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Workbook path is not a file: {workbook_path}")
    if workbook_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        suffixes = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"Unsupported workbook extension. Expected one of: {suffixes}")

    return workbook_path


def pandas_engine_for(workbook_path: Path) -> str:
    """Select the pandas engine for the workbook extension."""
    suffix = workbook_path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        return "openpyxl"
    if suffix == ".xls":
        # Legacy .xls files need xlrd. openpyxl does not support .xls.
        return "xlrd"
    raise ValueError(f"Unsupported workbook extension: {suffix}")


def inspect_xlsx_metadata(workbook_path: Path) -> list[dict[str, Any]]:
    """Inspect .xlsx/.xlsm sheet names and dimensions with openpyxl read-only."""
    workbook = None
    try:
        workbook = load_workbook(
            filename=workbook_path,
            read_only=True,
            data_only=True,
            keep_links=False,
        )

        metadata: list[dict[str, Any]] = []
        print("Workbook sheets:")
        for worksheet in workbook.worksheets:
            max_rows = worksheet.max_row
            max_columns = worksheet.max_column
            sheet_state = getattr(worksheet, "sheet_state", "visible")

            metadata.append(
                {
                    "sheet_name": worksheet.title,
                    "approx_max_rows": max_rows,
                    "approx_max_columns": max_columns,
                    "sheet_state": sheet_state,
                }
            )
            print(
                f"- {worksheet.title}: approx rows={max_rows}, "
                f"approx columns={max_columns}, state={sheet_state}"
            )
        return metadata
    except InvalidFileException as exc:
        raise ValueError(
            "openpyxl could not inspect this workbook. Confirm it is a valid "
            ".xlsx or .xlsm file."
        ) from exc
    finally:
        if workbook is not None:
            workbook.close()


def inspect_xls_metadata(workbook_path: Path) -> list[dict[str, Any]]:
    """Inspect legacy .xls sheet names using pandas/xlrd if available."""
    try:
        excel_file = pd.ExcelFile(workbook_path, engine="xlrd")
    except ImportError as exc:
        raise ImportError(
            "Legacy .xls files require the optional xlrd package. The .xlsx "
            "workflow uses openpyxl and is already supported."
        ) from exc

    print("Workbook sheets:")
    metadata = []
    for sheet_name in excel_file.sheet_names:
        metadata.append(
            {
                "sheet_name": sheet_name,
                "approx_max_rows": None,
                "approx_max_columns": None,
                "sheet_state": "unknown",
            }
        )
        print(
            f"- {sheet_name}: approx rows=unknown, "
            "approx columns=unknown, state=unknown"
        )
    return metadata


def inspect_workbook_metadata(workbook_path: Path) -> list[dict[str, Any]]:
    """Inspect workbook metadata without loading full sheet contents."""
    suffix = workbook_path.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        return inspect_xlsx_metadata(workbook_path)
    if suffix == ".xls":
        return inspect_xls_metadata(workbook_path)
    raise ValueError(f"Unsupported workbook extension: {suffix}")


def choose_first_relevant_sheet(metadata: list[dict[str, Any]]) -> str:
    """Choose the first visible sheet that appears to contain data."""
    if not metadata:
        raise ValueError("No sheets found in workbook.")

    for sheet in metadata:
        row_count = sheet.get("approx_max_rows")
        column_count = sheet.get("approx_max_columns")
        sheet_state = sheet.get("sheet_state", "visible")

        if sheet_state != "visible":
            continue
        if row_count is None or column_count is None:
            return str(sheet["sheet_name"])
        if row_count > 0 and column_count > 0:
            return str(sheet["sheet_name"])

    # If every sheet is hidden or has unknown dimensions, fall back to the first
    # listed sheet rather than making risky assumptions.
    return str(metadata[0]["sheet_name"])


def read_sample(
    workbook_path: Path,
    sheet_name: str,
    sample_rows: int = SAMPLE_ROWS,
) -> pd.DataFrame:
    """Read only a small sample from one sheet."""
    engine = pandas_engine_for(workbook_path)
    try:
        return pd.read_excel(
            workbook_path,
            sheet_name=sheet_name,
            nrows=sample_rows,
            engine=engine,
        )
    except ImportError as exc:
        if engine == "xlrd":
            raise ImportError(
                "Reading .xls files requires xlrd. Convert the file to .xlsx "
                "or install xlrd for legacy Excel support."
            ) from exc
        raise


def build_column_inventory(sample: pd.DataFrame) -> pd.DataFrame:
    """Create a simple column inventory for the sampled rows."""
    return pd.DataFrame(
        {
            "column_position": range(1, len(sample.columns) + 1),
            "column_name": [str(column) for column in sample.columns],
        }
    )


def build_data_types_table(sample: pd.DataFrame) -> pd.DataFrame:
    """Summarise pandas data types in the sample."""
    return pd.DataFrame(
        {
            "column_name": [str(column) for column in sample.columns],
            "pandas_dtype": [str(dtype) for dtype in sample.dtypes],
        }
    )


def build_missingness_summary(sample: pd.DataFrame) -> pd.DataFrame:
    """Calculate missingness counts and percentages for the sample."""
    row_count = len(sample)
    missing_count = sample.isna().sum()
    missing_pct = (missing_count / row_count * 100) if row_count else missing_count

    return pd.DataFrame(
        {
            "column_name": [str(column) for column in sample.columns],
            "missing_count": [int(missing_count[column]) for column in sample.columns],
            "missing_pct": [float(missing_pct[column]) for column in sample.columns],
            "non_missing_count": [
                int(row_count - missing_count[column]) for column in sample.columns
            ],
        }
    ).sort_values(["missing_pct", "column_name"], ascending=[False, True])


def ensure_output_dirs() -> None:
    """Create audit output directories if they are missing."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def save_audit_outputs(
    sample: pd.DataFrame,
    column_inventory: pd.DataFrame,
    data_types: pd.DataFrame,
    missingness: pd.DataFrame,
) -> dict[str, Path]:
    """Save the sample and audit tables."""
    ensure_output_dirs()

    output_paths = {
        "sample": INTERIM_DIR / "ber_sample_1000.csv",
        "column_inventory": TABLES_DIR / "column_inventory.csv",
        "data_types": TABLES_DIR / "data_types_sample.csv",
        "missingness": TABLES_DIR / "missingness_sample.csv",
    }

    sample.to_csv(output_paths["sample"], index=False)
    column_inventory.to_csv(output_paths["column_inventory"], index=False)
    data_types.to_csv(output_paths["data_types"], index=False)
    missingness.to_csv(output_paths["missingness"], index=False)

    return output_paths


def write_audit_notes(
    workbook_path: Path,
    file_size_text: str,
    metadata: list[dict[str, Any]],
    sample_sheet: str,
    sample: pd.DataFrame,
    sample_rows: int,
    output_paths: dict[str, Path],
) -> Path:
    """Write first-pass audit notes for the dissertation project."""
    ensure_output_dirs()
    notes_path = NOTES_DIR / "data_audit_notes.md"

    metadata_lines = []
    for sheet in metadata:
        metadata_lines.append(
            "| {sheet_name} | {rows} | {cols} | {state} |".format(
                sheet_name=sheet["sheet_name"],
                rows=sheet.get("approx_max_rows") or "unknown",
                cols=sheet.get("approx_max_columns") or "unknown",
                state=sheet.get("sheet_state") or "unknown",
            )
        )

    output_lines = [
        f"- Sample rows: `{output_paths['sample'].relative_to(PROJECT_ROOT)}`",
        "- Column inventory: "
        f"`{output_paths['column_inventory'].relative_to(PROJECT_ROOT)}`",
        f"- Data types: `{output_paths['data_types'].relative_to(PROJECT_ROOT)}`",
        f"- Missingness summary: `{output_paths['missingness'].relative_to(PROJECT_ROOT)}`",
    ]

    notes = "\n".join(
        [
            "# Data Audit Notes",
            "",
            "## Project Context",
            "",
            (
                "Project title: Which Irish Homes Should Be Retrofitted First? "
                "Explainable Machine Learning for Residential Retrofit "
                "Prioritisation Using the SEAI BER Dataset."
            ),
            "",
            "This is a safe first-pass audit. It does not modify the raw workbook "
            "and does not run any machine learning.",
            "",
            "## Raw Workbook Check",
            "",
            f"- Audit timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Workbook path: `{workbook_path.relative_to(PROJECT_ROOT)}`",
            "- File exists: yes",
            f"- File size: {file_size_text}",
            "",
            "## Workbook Metadata",
            "",
            "| Sheet name | Approx max rows | Approx max columns | State |",
            "| --- | ---: | ---: | --- |",
            *metadata_lines,
            "",
            "## Sample Loaded",
            "",
            f"- Sample sheet: `{sample_sheet}`",
            f"- Requested sample rows: {sample_rows:,}",
            f"- Loaded sample shape: {sample.shape[0]:,} rows x {sample.shape[1]:,} columns",
            "",
            "## Saved Outputs",
            "",
            *output_lines,
            "",
            "## Initial Notes And Next Steps",
            "",
            "- Review `column_inventory.csv` for expected BER fields and naming issues.",
            "- Review `data_types_sample.csv` before deciding on cleaning rules.",
            "- Review `missingness_sample.csv` to identify columns needing careful treatment.",
            "- Confirm the modelling target and exclusion rules before any feature engineering.",
            "- Avoid full-workbook loading until memory-safe import options are decided.",
            "",
        ]
    )

    notes_path.write_text(notes, encoding="utf-8")
    return notes_path


def run_audit(
    raw_file: str | Path | None = None,
    sample_rows: int = SAMPLE_ROWS,
) -> dict[str, Any]:
    """Run the safe first-pass BER workbook audit."""
    workbook_path = resolve_workbook_path(raw_file)
    file_size_text = format_file_size(workbook_path.stat().st_size)

    print(f"Workbook found: {workbook_path}")
    print(f"File exists: {workbook_path.exists()}")
    print(f"File size: {file_size_text}")

    metadata = inspect_workbook_metadata(workbook_path)
    sample_sheet = choose_first_relevant_sheet(metadata)
    print(f"Selected sample sheet: {sample_sheet}")
    print(f"Reading only the first {sample_rows:,} rows...")

    sample = read_sample(workbook_path, sample_sheet, sample_rows=sample_rows)
    print(f"Sample shape: {sample.shape[0]:,} rows x {sample.shape[1]:,} columns")

    column_inventory = build_column_inventory(sample)
    data_types = build_data_types_table(sample)
    missingness = build_missingness_summary(sample)

    output_paths = save_audit_outputs(
        sample=sample,
        column_inventory=column_inventory,
        data_types=data_types,
        missingness=missingness,
    )
    notes_path = write_audit_notes(
        workbook_path=workbook_path,
        file_size_text=file_size_text,
        metadata=metadata,
        sample_sheet=sample_sheet,
        sample=sample,
        sample_rows=sample_rows,
        output_paths=output_paths,
    )

    print("Saved outputs:")
    for label, path in output_paths.items():
        print(f"- {label}: {path}")
    print(f"- notes: {notes_path}")

    return {
        "workbook_path": workbook_path,
        "file_size": file_size_text,
        "metadata": metadata,
        "sample_sheet": sample_sheet,
        "sample": sample,
        "column_inventory": column_inventory,
        "data_types": data_types,
        "missingness": missingness,
        "output_paths": output_paths,
        "notes_path": notes_path,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run a safe first-pass audit of the SEAI BER Excel workbook."
    )
    parser.add_argument(
        "--raw-file",
        type=str,
        default=None,
        help="Optional path to the raw workbook. Defaults to data/raw BER dataset.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=SAMPLE_ROWS,
        help="Number of rows to sample from the selected sheet.",
    )
    return parser.parse_args()


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    run_audit(raw_file=args.raw_file, sample_rows=args.sample_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
