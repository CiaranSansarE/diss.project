"""AUDIT B1-B3: raw/canonical/cleaned counts, helper fields, spot-checks, stats.

Read-only verification. Independent implementations: does not import any repo script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "BERPublicSearch (3)" / "BERPublicsearch.txt"
CANONICAL = ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
CLEAN = ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"

CLAIMS = {
    "raw_data_rows": 1_411_418,
    "raw_columns": 211,
    "canonical_rows": 1_411_418,
    "canonical_columns": 216,
    "clean_rows": 1_151_242,
    "clean_columns": 248,
    "retention_percent": 81.566340,
    "mean_ber": 233.8933,
    "median_ber": 202.3200,
    "mean_co2": 53.4915,
    "median_co2": 44.3500,
    "skew_ber": 2.5480,
    "skew_co2": 3.4663,
    "year_min": 2009,
    "year_max": 2026,
    "post_scale_count": 6_821,
    "post_scale_percent": 0.592491,
    "neg_age_count": 69,
}

SPOT_ROW_INDICES = [0, 1, 999, 12_345, 123_456, 700_000, 1_048_575, 1_234_567, 1_411_417]
SPOT_COLUMN_HINTS = [
    "CountyName",
    "TypeofRating",
    "BerRating",
    "CO2Rating",
    "Year_of_Construction",
    "DateOfAssessment",
    "MainSpaceHeatingFuel",
]


def check(label: str, claimed, recomputed, tolerance: float = 0.0) -> None:
    if isinstance(claimed, (int, np.integer)) and tolerance == 0.0:
        ok = int(claimed) == int(recomputed)
    else:
        ok = abs(float(claimed) - float(recomputed)) <= tolerance
    status = "VERIFIED" if ok else "DISCREPANCY"
    print(f"[{status}] {label}: claimed={claimed} recomputed={recomputed}")


def stream_raw() -> tuple[list[str], int, int, dict[int, list[str]]]:
    """Count raw lines, check tab counts, capture spot rows."""
    spot_set = set(SPOT_ROW_INDICES)
    spot_rows: dict[int, list[str]] = {}
    bad_tab_lines = 0
    data_rows = 0
    with open(RAW, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        expected_tabs = len(header) - 1
        for line in handle:
            stripped = line.rstrip("\r\n")
            if data_rows == 0 and stripped == "" and line == "":
                break
            if stripped == "":
                # blank line: count only if file genuinely has an empty record
                if line in ("\n", "\r\n"):
                    # trailing newline at EOF produces no iteration entry; an empty
                    # line mid-file would mean a blank record - count and flag it
                    bad_tab_lines += 1
                    data_rows += 1
                continue
            if stripped.count("\t") != expected_tabs:
                bad_tab_lines += 1
            if data_rows in spot_set:
                spot_rows[data_rows] = stripped.split("\t")
            data_rows += 1
    return header, data_rows, bad_tab_lines, spot_rows


def main() -> None:
    print("=== B1: raw text file ===")
    header, data_rows, bad_tab_lines, spot_rows = stream_raw()
    check("raw data rows", CLAIMS["raw_data_rows"], data_rows)
    check("raw columns (header fields)", CLAIMS["raw_columns"], len(header))
    print(f"[INFO] lines with unexpected tab count: {bad_tab_lines}")

    print("\n=== B1: canonical parquet ===")
    canonical_meta = pq.ParquetFile(CANONICAL)
    canonical_names = canonical_meta.schema_arrow.names
    check("canonical rows", CLAIMS["canonical_rows"], canonical_meta.metadata.num_rows)
    check("canonical columns", CLAIMS["canonical_columns"], len(canonical_names))

    print("\n=== B2: helper fields and original-column preservation ===")
    raw_set, canonical_set = set(header), set(canonical_names)
    helpers = sorted(canonical_set - raw_set)
    missing_originals = sorted(raw_set - canonical_set)
    print(f"helper fields added ({len(helpers)}): {helpers}")
    print(f"original columns missing from canonical ({len(missing_originals)}): {missing_originals}")
    order_preserved = canonical_names[: len(header)] == header
    print(f"original column order preserved as first {len(header)} columns: {order_preserved}")

    print("\n=== B2: spot-check raw values vs canonical ===")
    spot_columns = [name for name in SPOT_COLUMN_HINTS if name in header]
    column_positions = {name: header.index(name) for name in spot_columns}
    canonical_spot = pq.read_table(CANONICAL, columns=spot_columns + ["assessment_year"]).to_pandas()
    mismatches = 0
    comparisons = 0
    for row_index, fields in sorted(spot_rows.items()):
        for name in spot_columns:
            raw_value = fields[column_positions[name]] if len(fields) > column_positions[name] else "<ROW TOO SHORT>"
            canonical_value = canonical_spot[name].iloc[row_index]
            canonical_value = "" if pd.isna(canonical_value) else str(canonical_value)
            comparisons += 1
            if raw_value != canonical_value and raw_value.strip() != canonical_value.strip():
                mismatches += 1
                print(f"  MISMATCH row {row_index} col {name}: raw={raw_value!r} canonical={canonical_value!r}")
    print(f"spot comparisons: {comparisons}, mismatches: {mismatches}")

    print("\n=== B2: date-parsing spot-check (raw DateOfAssessment -> assessment_year) ===")
    date_position = column_positions.get("DateOfAssessment")
    date_mismatches = 0
    for row_index, fields in sorted(spot_rows.items()):
        raw_date = fields[date_position] if date_position is not None else ""
        parsed = pd.to_datetime(" ".join(raw_date.split()), format="%b %d %Y %I:%M%p", errors="coerce")
        my_year = parsed.year if parsed is not pd.NaT else None
        stored_year = canonical_spot["assessment_year"].iloc[row_index]
        stored_year = None if pd.isna(stored_year) else int(stored_year)
        agree = my_year == stored_year
        if not agree:
            date_mismatches += 1
        print(f"  row {row_index}: raw={raw_date!r} -> my_year={my_year} stored={stored_year} {'OK' if agree else 'MISMATCH'}")
    print(f"date spot mismatches: {date_mismatches}")

    print("\n=== B3: cleaned dataset counts and stats ===")
    clean_meta = pq.ParquetFile(CLEAN)
    check("clean rows", CLAIMS["clean_rows"], clean_meta.metadata.num_rows)
    check("clean columns", CLAIMS["clean_columns"], len(clean_meta.schema_arrow.names))
    retention = clean_meta.metadata.num_rows / canonical_meta.metadata.num_rows * 100
    check("retention percent", CLAIMS["retention_percent"], retention, tolerance=0.000001)

    df = pd.read_parquet(
        CLEAN,
        columns=["berrating", "co2rating", "assessment_year", "construction_age", "flag_after_ber_scale_change"],
    )
    ber = pd.to_numeric(df["berrating"], errors="coerce")
    co2 = pd.to_numeric(df["co2rating"], errors="coerce")
    check("mean berrating", CLAIMS["mean_ber"], ber.mean(), tolerance=0.00005)
    check("median berrating", CLAIMS["median_ber"], ber.median(), tolerance=0.005)
    check("mean co2rating", CLAIMS["mean_co2"], co2.mean(), tolerance=0.00005)
    check("median co2rating", CLAIMS["median_co2"], co2.median(), tolerance=0.005)
    check("skew berrating (pandas)", CLAIMS["skew_ber"], ber.skew(), tolerance=0.00005)
    check("skew co2rating (pandas)", CLAIMS["skew_co2"], co2.skew(), tolerance=0.00005)
    years = pd.to_numeric(df["assessment_year"], errors="coerce")
    check("assessment year min", CLAIMS["year_min"], int(years.min()))
    check("assessment year max", CLAIMS["year_max"], int(years.max()))
    post = df["flag_after_ber_scale_change"].fillna(False).astype(bool)
    check("post-scale-change count", CLAIMS["post_scale_count"], int(post.sum()))
    check("post-scale-change percent", CLAIMS["post_scale_percent"], post.mean() * 100, tolerance=0.000001)
    age = pd.to_numeric(df["construction_age"], errors="coerce")
    check("construction_age < 0 count", CLAIMS["neg_age_count"], int((age < 0).sum()))
    print(f"[INFO] missing berrating in cleaned: {int(ber.isna().sum())}, missing co2rating: {int(co2.isna().sum())}")


if __name__ == "__main__":
    main()
