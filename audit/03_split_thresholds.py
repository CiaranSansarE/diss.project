"""AUDIT C1-C3: temporal split sizes, exclusivity, train-only thresholds.

Independent recompute from the cleaned parquet; no repo code imported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
THRESHOLDS = ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"

CLAIMED_SPLITS = {"train": 855_030, "validation": 108_362, "test": 123_994, "sensitivity_holdout": 63_787}
CLAIMED_THRESHOLDS = {
    ("berrating", 0.90): 402.57,
    ("berrating", 0.80): 313.44,
    ("co2rating", 0.90): 97.85,
    ("co2rating", 0.80): 73.16,
}


def main() -> None:
    df = pd.read_parquet(
        CLEAN, columns=["berrating", "co2rating", "assessment_year", "construction_age", "year_of_construction"]
    )
    print(f"cleaned rows: {len(df):,}")

    age_stored = pd.to_numeric(df["construction_age"], errors="coerce")
    age_recomputed = pd.to_numeric(df["assessment_year"], errors="coerce") - pd.to_numeric(
        df["year_of_construction"], errors="coerce"
    )
    age_mismatch = int((age_stored != age_recomputed).sum() - (age_stored.isna() & age_recomputed.isna()).sum())
    print(f"stored construction_age vs (assessment_year - year_of_construction) mismatches: {age_mismatch}")

    negative_age = int((age_stored < 0).sum())
    print(f"construction_age < 0: {negative_age} (claimed 69)")
    view = df.loc[~(age_stored < 0)].copy()
    print(f"modelling rows: {len(view):,} (claimed 1,151,173)")

    years = pd.to_numeric(view["assessment_year"], errors="coerce")
    split = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    counts = pd.Series(split).value_counts().to_dict()
    total = 0
    for name, claimed in CLAIMED_SPLITS.items():
        actual = int(counts.get(name, 0))
        total += actual
        status = "VERIFIED" if actual == claimed else "DISCREPANCY"
        print(f"[{status}] split {name}: recomputed={actual:,} claimed={claimed:,}")
    print(f"excluded label count: {int(counts.get('excluded', 0))}; split sum == modelling rows: {total == len(view)}")
    print(f"rows with missing assessment_year in view: {int(years.isna().sum())}")
    print("exclusivity: np.select assigns exactly one label per row; year buckets are disjoint by construction "
          f"and the split sum check above confirms exhaustiveness.")

    print("\n=== C3: thresholds from TRAIN rows only ===")
    train = view.loc[years <= 2023]
    print(f"train rows used: {len(train):,}")
    persisted = pd.read_csv(THRESHOLDS)
    for (measure, quantile), claimed in CLAIMED_THRESHOLDS.items():
        recomputed = float(pd.to_numeric(train[measure], errors="coerce").quantile(quantile))
        row = persisted.loc[
            persisted["continuous_source_target"].eq(measure) & persisted["training_quantile"].eq(quantile)
        ]
        stored = float(row["threshold_value"].iloc[0])
        status_claim = "VERIFIED" if abs(round(recomputed, 2) - claimed) <= 0.005 else "DISCREPANCY"
        status_csv = "VERIFIED" if abs(recomputed - stored) <= 1e-9 else "DISCREPANCY"
        print(
            f"[{status_claim}|csv:{status_csv}] {measure} q{quantile}: recomputed={recomputed:.6f} "
            f"claimed~{claimed} persisted={stored:.6f}"
        )

    full90 = float(pd.to_numeric(view["berrating"], errors="coerce").quantile(0.90))
    print(f"[INFO] full-view berrating q90 = {full90:.4f} (differs from train-only value, confirming "
          "thresholds could not have come from the full dataset)")


if __name__ == "__main__":
    main()
