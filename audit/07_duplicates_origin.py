"""AUDIT B5 follow-up: where do the exact duplicates come from, and do they span splits?

Checks duplicate raw text lines, duplicate canonical rows, and the split/year profile
of the cleaned exact duplicates.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "BERPublicSearch (3)" / "BERPublicsearch.txt"
CANONICAL = ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
CLEAN = ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"


def main() -> None:
    print("=== raw text: exact duplicate lines ===")
    counts: Counter = Counter()
    with open(RAW, "r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        handle.readline()  # header
        for line in handle:
            digest = hashlib.blake2b(line.rstrip("\r\n").encode("utf-8"), digest_size=16).digest()
            counts[digest] += 1
    raw_rows = sum(counts.values())
    raw_dup_rows = sum(value for value in counts.values() if value > 1)
    raw_surplus = sum(value - 1 for value in counts.values() if value > 1)
    print(f"raw data rows: {raw_rows:,}; rows in duplicate groups: {raw_dup_rows:,}; surplus rows: {raw_surplus:,}")

    print("\n=== canonical: exact duplicate rows (all 216 columns) ===")
    canonical = pd.read_parquet(CANONICAL)
    canonical_hashes = pd.util.hash_pandas_object(canonical, index=False)
    canonical_dup = int(canonical_hashes.duplicated(keep=False).sum())
    canonical_surplus = int(canonical_hashes.duplicated(keep="first").sum())
    print(f"rows in duplicate groups: {canonical_dup:,}; surplus rows: {canonical_surplus:,}")
    del canonical, canonical_hashes

    print("\n=== cleaned: duplicate profile by split/year ===")
    clean = pd.read_parquet(CLEAN)
    hashes = pd.util.hash_pandas_object(clean, index=False)
    dup_mask = hashes.duplicated(keep=False).to_numpy()
    years = pd.to_numeric(clean["assessment_year"], errors="coerce")
    split = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    profile = pd.Series(split[dup_mask]).value_counts()
    print(f"rows in duplicate groups: {int(dup_mask.sum()):,}; surplus: {int(hashes.duplicated(keep='first').sum()):,}")
    print("duplicate rows by split (duplicates share identical DateOfAssessment, so a group can never span splits):")
    print(profile.to_string())
    year_profile = pd.Series(years[dup_mask]).value_counts().sort_index()
    print("duplicate rows by assessment year:")
    print(year_profile.to_string())


if __name__ == "__main__":
    main()
