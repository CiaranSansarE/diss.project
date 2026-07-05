"""Audit raw SEAI BER files for native-source availability and Excel truncation.

This script scans `data/raw/`, inspects candidate zip/CSV/text/Excel files,
and writes audit outputs. It does not delete, overwrite, extract, or modify
raw data, existing parquet files, model outputs, or prior analysis artifacts.
"""

from __future__ import annotations

import csv
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

EXCEL_LIMIT_TOTAL_ROWS = 1_048_576
EXCEL_LIMIT_DATA_ROWS = 1_048_575
TEXT_EXTENSIONS = {".csv", ".txt", ".tsv"}
EXCEL_EXTENSIONS = {".xls", ".xlsx"}
ZIP_EXTENSIONS = {".zip"}
CANDIDATE_EXTENSIONS = TEXT_EXTENSIONS | EXCEL_EXTENSIONS | ZIP_EXTENSIONS
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dirs() -> None:
    """Create output directories if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def safe_output_path(path: Path) -> Path:
    """Avoid overwriting existing audit outputs."""
    if not path.exists():
        return path
    return path.with_name(f"{path.stem}_{RUN_TIMESTAMP}{path.suffix}")


def write_csv(df: pd.DataFrame, path: Path) -> Path:
    """Write a CSV without overwriting an existing file."""
    out_path = safe_output_path(path)
    df.to_csv(out_path, index=False)
    return out_path


def write_text(text: str, path: Path) -> Path:
    """Write a text file without overwriting an existing file."""
    out_path = safe_output_path(path)
    out_path.write_text(text, encoding="utf-8")
    return out_path


def rel_path(path: Path) -> str:
    """Return a project-relative path when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def file_size_mib(size_bytes: int) -> float:
    """Convert bytes to MiB."""
    return round(size_bytes / (1024 * 1024), 3)


def scan_raw_files() -> pd.DataFrame:
    """List all files under data/raw recursively."""
    rows: list[dict[str, Any]] = []
    if not RAW_DIR.exists():
        return pd.DataFrame(
            columns=["path", "file_name", "extension", "size_bytes", "size_mib", "modified_time"]
        )

    for path in sorted(RAW_DIR.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        rows.append(
            {
                "path": rel_path(path),
                "file_name": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": stat.st_size,
                "size_mib": file_size_mib(stat.st_size),
                "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            }
        )
    return pd.DataFrame(rows)


def list_zip_contents(zip_paths: list[Path]) -> pd.DataFrame:
    """List zip members without extracting them."""
    rows: list[dict[str, Any]] = []
    for zip_path in zip_paths:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for info in zf.infolist():
                    modified = ""
                    if info.date_time:
                        modified = datetime(*info.date_time).isoformat(timespec="seconds")
                    rows.append(
                        {
                            "zip_path": rel_path(zip_path),
                            "zip_file_name": zip_path.name,
                            "member_name": info.filename,
                            "member_extension": Path(info.filename).suffix.lower(),
                            "is_directory": info.is_dir(),
                            "uncompressed_size_bytes": info.file_size,
                            "compressed_size_bytes": info.compress_size,
                            "modified_time": modified,
                            "error": "",
                        }
                    )
        except Exception as exc:
            rows.append(
                {
                    "zip_path": rel_path(zip_path),
                    "zip_file_name": zip_path.name,
                    "member_name": "",
                    "member_extension": "",
                    "is_directory": "",
                    "uncompressed_size_bytes": "",
                    "compressed_size_bytes": "",
                    "modified_time": "",
                    "error": str(exc),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "zip_path",
            "zip_file_name",
            "member_name",
            "member_extension",
            "is_directory",
            "uncompressed_size_bytes",
            "compressed_size_bytes",
            "modified_time",
            "error",
        ],
    )


def decode_sample(raw: bytes) -> tuple[str, str]:
    """Decode a small byte sample using common encodings."""
    for encoding in ["utf-8-sig", "utf-8", "cp1252", "latin-1"]:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace"), "latin-1_replace"


def read_text_sample(path: Path, sample_bytes: int = 131_072) -> tuple[str, str]:
    """Read and decode a small sample from a text-like file."""
    with path.open("rb") as handle:
        raw = handle.read(sample_bytes)
    return decode_sample(raw)


def infer_delimiter(path: Path, sample_text: str) -> str:
    """Infer delimiter from a text sample."""
    if path.suffix.lower() == ".tsv":
        return "\t"
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=[",", "\t", ";", "|"])
        return dialect.delimiter
    except Exception:
        candidates = [",", "\t", ";", "|"]
        lines = [line for line in sample_text.splitlines()[:25] if line.strip()]
        counts = {
            delimiter: sum(line.count(delimiter) for line in lines)
            for delimiter in candidates
        }
        return max(counts, key=counts.get) if counts else ","


def count_lines_binary(path: Path, chunk_size: int = 8 * 1024 * 1024) -> int:
    """Count lines without loading the full file into memory."""
    total_newlines = 0
    last_byte = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            total_newlines += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if total_newlines == 0 and path.stat().st_size == 0:
        return 0
    if last_byte and last_byte != b"\n":
        return total_newlines + 1
    return total_newlines


def read_header(path: Path, encoding: str, delimiter: str) -> list[str]:
    """Read the header row from a text-like file."""
    with path.open("r", encoding=encoding, errors="replace", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        return next(reader, [])


def normalise_name(name: str) -> str:
    """Normalise a column name for loose matching."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def find_column(columns: list[str], candidates: list[str]) -> str | None:
    """Find a column by exact or normalised name."""
    normalised = {normalise_name(col): col for col in columns}
    for candidate in candidates:
        key = normalise_name(candidate)
        if key in normalised:
            return normalised[key]
    return None


def assess_row_count(estimated_data_rows: int | None) -> str:
    """Compare text data row count with the Excel-limited row count."""
    if estimated_data_rows is None:
        return "not_available"
    if estimated_data_rows > EXCEL_LIMIT_DATA_ROWS:
        return "larger_than_excel_limited_file"
    if estimated_data_rows == EXCEL_LIMIT_DATA_ROWS:
        return "equals_excel_limited_file"
    return "smaller_than_excel_limited_file"


def audit_text_candidates(text_paths: list[Path]) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Audit CSV/TXT/TSV candidates."""
    rows: list[dict[str, Any]] = []
    metadata: dict[str, dict[str, Any]] = {}
    columns = [
        "path",
        "file_name",
        "extension",
        "size_bytes",
        "size_mib",
        "inferred_encoding",
        "inferred_delimiter",
        "total_lines",
        "estimated_data_rows",
        "column_count",
        "sample_rows_read",
        "has_date_of_assessment",
        "has_typeofrating",
        "has_energy_rating",
        "row_count_vs_excel_limited_file",
        "error",
    ]
    for path in text_paths:
        print(f"Auditing text candidate: {path}")
        row: dict[str, Any] = {
            "path": rel_path(path),
            "file_name": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat().st_size,
            "size_mib": file_size_mib(path.stat().st_size),
            "inferred_encoding": "",
            "inferred_delimiter": "",
            "total_lines": None,
            "estimated_data_rows": None,
            "column_count": None,
            "sample_rows_read": None,
            "has_date_of_assessment": False,
            "has_typeofrating": False,
            "has_energy_rating": False,
            "row_count_vs_excel_limited_file": "not_available",
            "error": "",
        }
        try:
            sample_text, encoding = read_text_sample(path)
            delimiter = infer_delimiter(path, sample_text)
            total_lines = count_lines_binary(path)
            data_rows = max(total_lines - 1, 0) if total_lines else 0
            header = read_header(path, encoding, delimiter)
            sample = pd.read_csv(
                path,
                sep=delimiter,
                encoding=encoding,
                nrows=10_000,
                low_memory=False,
                on_bad_lines="skip",
            )

            date_col = find_column(header, ["DateOfAssessment", "assessment_year"])
            type_col = find_column(header, ["TypeofRating"])
            energy_col = find_column(header, ["EnergyRating"])

            row.update(
                {
                    "inferred_encoding": encoding,
                    "inferred_delimiter": "\\t" if delimiter == "\t" else delimiter,
                    "total_lines": total_lines,
                    "estimated_data_rows": data_rows,
                    "column_count": len(header),
                    "sample_rows_read": len(sample),
                    "has_date_of_assessment": bool(date_col),
                    "has_typeofrating": bool(type_col),
                    "has_energy_rating": bool(energy_col),
                    "row_count_vs_excel_limited_file": assess_row_count(data_rows),
                }
            )
            metadata[str(path)] = {
                "path": path,
                "encoding": encoding,
                "delimiter": delimiter,
                "header": header,
                "date_col": date_col,
                "type_col": type_col,
                "energy_col": energy_col,
                "estimated_data_rows": data_rows,
            }
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns), metadata


def audit_excel_candidates(excel_paths: list[Path]) -> pd.DataFrame:
    """Inspect Excel workbook sheets without loading all cell values."""
    rows: list[dict[str, Any]] = []
    for path in excel_paths:
        print(f"Auditing Excel candidate: {path}")
        if path.suffix.lower() == ".xls":
            rows.append(
                {
                    "path": rel_path(path),
                    "file_name": path.name,
                    "extension": path.suffix.lower(),
                    "sheet_name": "",
                    "max_rows": None,
                    "estimated_data_rows": None,
                    "max_columns": None,
                    "excel_row_limit_warning": "not_checked_xls_requires_legacy_reader",
                    "error": "Legacy .xls inspection is not supported by openpyxl.",
                }
            )
            continue
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                max_rows = worksheet.max_row
                max_columns = worksheet.max_column
                data_rows = max(max_rows - 1, 0) if max_rows else None
                warning = bool(max_rows == EXCEL_LIMIT_TOTAL_ROWS or data_rows == EXCEL_LIMIT_DATA_ROWS)
                rows.append(
                    {
                        "path": rel_path(path),
                        "file_name": path.name,
                        "extension": path.suffix.lower(),
                        "sheet_name": sheet_name,
                        "max_rows": max_rows,
                        "estimated_data_rows": data_rows,
                        "max_columns": max_columns,
                        "excel_row_limit_warning": "yes" if warning else "no",
                        "error": "",
                    }
                )
            workbook.close()
        except Exception as exc:
            rows.append(
                {
                    "path": rel_path(path),
                    "file_name": path.name,
                    "extension": path.suffix.lower(),
                    "sheet_name": "",
                    "max_rows": None,
                    "estimated_data_rows": None,
                    "max_columns": None,
                    "excel_row_limit_warning": "not_available",
                    "error": str(exc),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "path",
            "file_name",
            "extension",
            "sheet_name",
            "max_rows",
            "estimated_data_rows",
            "max_columns",
            "excel_row_limit_warning",
            "error",
        ],
    )


def parse_assessment_year(series: pd.Series) -> pd.Series:
    """Parse assessment year from raw date strings or numeric year values."""
    numeric = pd.to_numeric(series, errors="coerce")
    plausible_year = numeric.between(1900, 2100)
    output = pd.Series(pd.NA, index=series.index, dtype="Int64")
    output.loc[plausible_year] = numeric.loc[plausible_year].astype("Int64")

    needs_date_parse = ~plausible_year
    if needs_date_parse.any():
        cleaned = (
            series.loc[needs_date_parse]
            .astype("string")
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        parsed = pd.to_datetime(cleaned, format="%b %d %Y %I:%M%p", errors="coerce")
        fallback_mask = parsed.isna()
        if fallback_mask.any():
            parsed.loc[fallback_mask] = pd.to_datetime(cleaned.loc[fallback_mask], errors="coerce")
        output.loc[needs_date_parse] = parsed.dt.year.astype("Int64")
    return output


def update_counter(counter: Counter, values: pd.Series) -> None:
    """Update a value counter, preserving missing values as Missing."""
    cleaned = values.astype("string").fillna("Missing")
    counter.update(cleaned.tolist())


def create_distribution_frames(metadata: dict[str, dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create year, TypeofRating, and EnergyRating distributions from native text files."""
    year_rows: list[dict[str, Any]] = []
    type_rows: list[dict[str, Any]] = []
    energy_rows: list[dict[str, Any]] = []

    for info in metadata.values():
        relevant_cols = [col for col in [info["date_col"], info["type_col"], info["energy_col"]] if col]
        if not relevant_cols:
            continue

        year_counter: Counter = Counter()
        type_counter: Counter = Counter()
        energy_counter: Counter = Counter()
        rows_evaluated = 0
        try:
            for chunk in pd.read_csv(
                info["path"],
                sep=info["delimiter"],
                encoding=info["encoding"],
                usecols=relevant_cols,
                chunksize=200_000,
                low_memory=False,
                on_bad_lines="skip",
            ):
                rows_evaluated += len(chunk)
                if info["date_col"] in chunk.columns:
                    years = parse_assessment_year(chunk[info["date_col"]]).astype("string").fillna("Missing")
                    year_counter.update(years.tolist())
                if info["type_col"] in chunk.columns:
                    update_counter(type_counter, chunk[info["type_col"]])
                if info["energy_col"] in chunk.columns:
                    update_counter(energy_counter, chunk[info["energy_col"]])
        except Exception as exc:
            note = f"Distribution read failed: {exc}"
            year_rows.append(
                {
                    "path": rel_path(info["path"]),
                    "assessment_year": "error",
                    "count": None,
                    "percent": None,
                    "rows_evaluated": rows_evaluated,
                    "note": note,
                }
            )
            continue

        for value, count in sorted(year_counter.items(), key=lambda item: str(item[0])):
            year_rows.append(
                {
                    "path": rel_path(info["path"]),
                    "assessment_year": value,
                    "count": count,
                    "percent": round(count / rows_evaluated * 100, 6) if rows_evaluated else None,
                    "rows_evaluated": rows_evaluated,
                    "note": "Full chunked read from native text candidate.",
                }
            )
        for value, count in type_counter.most_common():
            type_rows.append(
                {
                    "path": rel_path(info["path"]),
                    "typeofrating": value,
                    "count": count,
                    "percent": round(count / rows_evaluated * 100, 6) if rows_evaluated else None,
                    "rows_evaluated": rows_evaluated,
                    "note": "Full chunked read from native text candidate.",
                }
            )
        for value, count in energy_counter.most_common():
            energy_rows.append(
                {
                    "path": rel_path(info["path"]),
                    "energyrating": value,
                    "count": count,
                    "percent": round(count / rows_evaluated * 100, 6) if rows_evaluated else None,
                    "rows_evaluated": rows_evaluated,
                    "note": "Full chunked read from native text candidate.",
                }
            )

    year_df = pd.DataFrame(
        year_rows,
        columns=["path", "assessment_year", "count", "percent", "rows_evaluated", "note"],
    )
    type_df = pd.DataFrame(
        type_rows,
        columns=["path", "typeofrating", "count", "percent", "rows_evaluated", "note"],
    )
    energy_df = pd.DataFrame(
        energy_rows,
        columns=["path", "energyrating", "count", "percent", "rows_evaluated", "note"],
    )
    return year_df, type_df, energy_df


def choose_recommendation(text_df: pd.DataFrame, has_native_text: bool) -> tuple[str, str]:
    """Choose recommendation text and next-step instruction."""
    if not has_native_text or text_df.empty:
        return (
            "No native CSV/text file found. Re-download the zipped SEAI BER full dataset and extract the CSV/text file without opening in Excel.",
            "Re-download the zipped full SEAI BER Research Tool dataset, keep the zip unchanged, and extract the native CSV/text file without opening it in Excel.",
        )

    valid_counts = pd.to_numeric(text_df.get("estimated_data_rows"), errors="coerce").dropna()
    if valid_counts.empty:
        return (
            "Native CSV/text file found, but row count could not be verified. Re-check the file and SEAI download documentation.",
            "Inspect the native text file manually and rerun the audit.",
        )

    max_rows = int(valid_counts.max())
    if max_rows > EXCEL_LIMIT_DATA_ROWS:
        return (
            "Native CSV/text file found and appears larger than Excel-limited file. Rebuild the canonical parquet from native source.",
            "Proceed to native canonical rebuild.",
        )
    if max_rows == EXCEL_LIMIT_DATA_ROWS:
        return (
            "Native CSV/text file found but row count equals Excel-limited file. Verify with SEAI download and documentation.",
            "Verify the SEAI source documentation before deciding whether the xlsx-based pipeline is complete.",
        )
    return (
        "Native CSV/text file found but has fewer rows than the Excel-limited file. Verify that the correct full native source was downloaded.",
        "Re-check the native download and rerun this audit with the full SEAI file.",
    )


def write_notes(
    inventory_df: pd.DataFrame,
    zip_df: pd.DataFrame,
    text_df: pd.DataFrame,
    excel_df: pd.DataFrame,
    recommendation: str,
    next_step: str,
) -> Path:
    """Write native raw audit notes."""
    file_count = len(inventory_df)
    zip_count = int(inventory_df["extension"].isin(ZIP_EXTENSIONS).sum()) if not inventory_df.empty else 0
    text_count = int(inventory_df["extension"].isin(TEXT_EXTENSIONS).sum()) if not inventory_df.empty else 0
    excel_count = int(inventory_df["extension"].isin(EXCEL_EXTENSIONS).sum()) if not inventory_df.empty else 0
    row_limit_warning = (
        "yes"
        if not excel_df.empty and excel_df["excel_row_limit_warning"].astype(str).str.lower().eq("yes").any()
        else "no"
    )

    if not text_df.empty and "estimated_data_rows" in text_df.columns:
        row_lines = "\n".join(
            f"- `{row['path']}`: {row['estimated_data_rows']} estimated data rows; "
            f"{row['row_count_vs_excel_limited_file']}."
            for _, row in text_df.iterrows()
        )
    else:
        row_lines = "- No native CSV/text row count is available."

    files_summary = "\n".join(
        f"- `{row['path']}` ({row['extension']}): {row['size_bytes']} bytes / {row['size_mib']} MiB"
        for _, row in inventory_df.iterrows()
    ) or "- No files found in `data/raw/`."

    zip_summary = ""
    if zip_count:
        zip_summary = (
            f"\n\nZip contents were listed without extraction. Rows written: {len(zip_df)}."
        )

    notes = f"""# Native Raw Audit V1 Notes

## Purpose

This audit checks whether the current project source may be Excel-truncated. The current xlsx source has 1,048,575 data rows, which equals Excel's maximum row capacity minus one header row.

## Files found

Files found in `data/raw/`: {file_count}

- Zip files found: {zip_count}
- CSV/TXT/TSV files found: {text_count}
- Excel files found: {excel_count}

{files_summary}{zip_summary}

## Excel row-limit warning

Excel row-limit warning: **{row_limit_warning}**

Any sheet reported with `excel_row_limit_warning = yes` has either 1,048,576 total rows or 1,048,575 estimated data rows.

## Native CSV/text availability

Native CSV/text file found: **{"yes" if text_count else "no"}**

## Row-count comparison

{row_lines}

## Recommendation

{recommendation}

## Next step

{next_step}
"""
    return write_text(notes, NOTES_DIR / "native_raw_audit_v1_notes.md")


def print_terminal_summary(
    inventory_df: pd.DataFrame,
    text_df: pd.DataFrame,
    excel_df: pd.DataFrame,
    recommendation: str,
    output_paths: dict[str, Path],
) -> None:
    """Print the requested terminal summary."""
    files_found = len(inventory_df)
    zip_found = int(inventory_df["extension"].isin(ZIP_EXTENSIONS).sum()) if not inventory_df.empty else 0
    text_found = int(inventory_df["extension"].isin(TEXT_EXTENSIONS).sum()) if not inventory_df.empty else 0
    excel_found = int(inventory_df["extension"].isin(EXCEL_EXTENSIONS).sum()) if not inventory_df.empty else 0
    warning = (
        "yes"
        if not excel_df.empty and excel_df["excel_row_limit_warning"].astype(str).str.lower().eq("yes").any()
        else "no"
    )
    native_count = "not available"
    if not text_df.empty and "estimated_data_rows" in text_df.columns:
        counts = pd.to_numeric(text_df["estimated_data_rows"], errors="coerce").dropna()
        if not counts.empty:
            native_count = f"{int(counts.max()):,}"

    print("\nNative raw audit v1 summary")
    print(f"Files found: {files_found}")
    print(f"Zip files found: {zip_found}")
    print(f"CSV/TXT/TSV files found: {text_found}")
    print(f"Excel files found: {excel_found}")
    print(f"xlsx row-limit warning: {warning}")
    print(f"Native CSV row count if available: {native_count}")
    print(f"Recommendation: {recommendation}")
    print("\nOutput paths:")
    for label, path in output_paths.items():
        print(f"- {label}: {path}")


def main() -> None:
    """Run the native raw-file audit."""
    ensure_dirs()

    inventory_df = scan_raw_files()
    file_paths = [PROJECT_ROOT / path for path in inventory_df["path"].tolist()] if not inventory_df.empty else []
    zip_paths = [path for path in file_paths if path.suffix.lower() in ZIP_EXTENSIONS]
    text_paths = [path for path in file_paths if path.suffix.lower() in TEXT_EXTENSIONS]
    excel_paths = [path for path in file_paths if path.suffix.lower() in EXCEL_EXTENSIONS]

    zip_df = list_zip_contents(zip_paths)
    text_df, text_metadata = audit_text_candidates(text_paths)
    excel_df = audit_excel_candidates(excel_paths)
    year_df, type_df, energy_df = create_distribution_frames(text_metadata)
    recommendation, next_step = choose_recommendation(text_df, bool(text_paths))

    output_paths: dict[str, Path] = {}
    output_paths["file_inventory"] = write_csv(
        inventory_df,
        TABLES_DIR / "native_raw_file_inventory_v1.csv",
    )
    output_paths["zip_contents"] = write_csv(
        zip_df,
        TABLES_DIR / "native_zip_contents_v1.csv",
    )
    output_paths["row_count_check"] = write_csv(
        text_df,
        TABLES_DIR / "native_raw_row_count_check_v1.csv",
    )
    output_paths["excel_dimension_check"] = write_csv(
        excel_df,
        TABLES_DIR / "native_excel_dimension_check_v1.csv",
    )
    output_paths["year_distribution"] = write_csv(
        year_df,
        TABLES_DIR / "native_raw_year_distribution_v1.csv",
    )
    output_paths["typeofrating_distribution"] = write_csv(
        type_df,
        TABLES_DIR / "native_raw_typeofrating_distribution_v1.csv",
    )
    output_paths["energy_rating_distribution"] = write_csv(
        energy_df,
        TABLES_DIR / "native_raw_energy_rating_distribution_v1.csv",
    )
    output_paths["notes"] = write_notes(
        inventory_df,
        zip_df,
        text_df,
        excel_df,
        recommendation,
        next_step,
    )

    print_terminal_summary(inventory_df, text_df, excel_df, recommendation, output_paths)


if __name__ == "__main__":
    main()
