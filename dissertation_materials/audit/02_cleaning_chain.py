"""AUDIT B4: independently replay the documented cleaning chain from the canonical.

Implements the documented rules directly from canonical ORIGINAL columns (no repo code
imported) and compares each step's removal count to outputs/tables/cleaning_log_native_v1.csv.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
LOG = ROOT / "outputs" / "tables" / "cleaning_log_native_v1.csv"

EXPECTED_FINAL = 1_151_242


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve(names: list[str], key: str) -> str:
    matches = [name for name in names if norm(name) == norm(key)]
    if len(matches) != 1:
        raise SystemExit(f"cannot resolve column {key!r}: {matches}")
    return matches[0]


def main() -> None:
    names = pq.read_schema(CANONICAL).names
    originals = {
        "typeofrating": resolve(names, "TypeofRating"),
        "ber": resolve(names, "BerRating"),
        "co2": resolve(names, "CO2Rating"),
        "floor": resolve(names, "GroundFloorAreasqm"),
        "yoc": resolve(names, "Year_of_Construction"),
        "date": resolve(names, "DateOfAssessment"),
    }
    print(f"resolved columns: {originals}")
    df = pd.read_parquet(CANONICAL, columns=list(originals.values()))
    df.columns = list(originals.keys())
    print(f"canonical rows: {len(df):,}")

    rating = df["typeofrating"].astype("string").str.strip()
    ber = pd.to_numeric(df["ber"], errors="coerce")
    co2 = pd.to_numeric(df["co2"], errors="coerce")
    floor = pd.to_numeric(df["floor"], errors="coerce")
    yoc = pd.to_numeric(df["yoc"], errors="coerce")

    date_string = df["date"].astype("string").str.replace(r"\s+", " ", regex=True).str.strip()
    date_string = date_string.mask(
        date_string.isna() | date_string.eq("") | date_string.str.lower().isin({"nat", "nan", "none", "<na>"})
    )
    parsed = pd.to_datetime(date_string, format="%b %d %Y %I:%M%p", errors="coerce")
    year = parsed.dt.year
    invalid_year = parsed.isna() | year.lt(2009).fillna(True) | year.gt(2026).fillna(True)

    steps = [
        (1, "Keep existing ratings", rating.eq("Existing").fillna(False)),
        (2, "Remove missing target values", ~(ber.isna() | co2.isna())),
        (3, "Remove non-positive BER ratings", ~ber.le(0).fillna(False)),
        (4, "Remove negative CO2 ratings", ~co2.lt(0).fillna(False)),
        (5, "Remove extreme high BER ratings", ~ber.gt(1500).fillna(False)),
        (6, "Remove extreme high CO2 ratings", ~co2.gt(500).fillna(False)),
        (7, "Remove missing or non-positive floor area", ~(floor.isna() | floor.le(0).fillna(False))),
        (8, "Remove extreme high floor area", ~floor.gt(1000).fillna(False)),
        (9, "Remove future construction years", ~yoc.gt(2026).fillna(False)),
        (10, "Remove invalid assessment years", ~invalid_year),
    ]

    log = pd.read_csv(LOG)
    keep = pd.Series(True, index=df.index)
    rows_before = len(df)
    all_match = True
    for step_number, label, mask in steps:
        keep_next = keep & mask.fillna(False)
        removed = int(keep.sum() - keep_next.sum())
        logged_row = log.loc[log["step_number"].eq(step_number)]
        logged = int(logged_row["rows_removed"].iloc[0]) if not logged_row.empty else None
        status = "VERIFIED" if removed == logged else "DISCREPANCY"
        if removed != logged:
            all_match = False
        print(f"[{status}] step {step_number} ({label}): recomputed removed={removed:,} logged={logged:,}")
        keep = keep_next

    final = int(keep.sum())
    status = "VERIFIED" if final == EXPECTED_FINAL else "DISCREPANCY"
    print(f"[{status}] final cleaned rows: recomputed={final:,} claimed={EXPECTED_FINAL:,}")
    print(f"raw->cleaned removed total: {rows_before - final:,}")
    set_missing_steps = log.loc[log["step_number"].ge(11)]
    print("\nset-missing (non-row-removing) steps in log:")
    for _, row in set_missing_steps.iterrows():
        print(f"  step {int(row['step_number'])}: rows_removed={int(row['rows_removed'])} ({row['rule']})")
    print(f"\nall row-filter steps match the cleaning log: {all_match}")


if __name__ == "__main__":
    main()
