"""AUDIT E5/E6 + twin claims: disagreement cells, SHAP outputs, feature-twin rates.

Independent recomputation from the cleaned parquet and saved predictions; the twin
signatures are rebuilt from scratch here (third independent implementation).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
PREDICTIONS = ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"
TABLES = ROOT / "outputs" / "tables"

CLAIMED_CELLS = {
    "low_both_or_middle": 888_165,
    "high_both": 197_377,
    "high_ber_not_high_co2": 32_856,
    "high_co2_not_high_ber": 32_844,
}
CLAIMED_TWIN_RATES = {"A": 76.71, "B": 40.42, "C": 97.72}


def main() -> None:
    columns = [
        "berrating", "co2rating", "countyname", "dwellingtypedescr", "construction_period",
        "groundfloorarea_sq_m", "mainspaceheatingfuel", "mainwaterheatingfuel",
        "year_of_construction", "floor_area_band", "assessment_year", "construction_age",
    ]
    df = pd.read_parquet(CLEAN, columns=columns)
    print(f"cleaned rows: {len(df):,}")

    print("\n=== E6: disagreement cells (full-data top-20%) ===")
    ber = pd.to_numeric(df["berrating"], errors="coerce")
    co2 = pd.to_numeric(df["co2rating"], errors="coerce")
    for method_name, high_ber, high_co2 in [
        (
            "percentile rank >= 0.80 (EDA definition)",
            ber.rank(pct=True, method="average") >= 0.80,
            co2.rank(pct=True, method="average") >= 0.80,
        ),
        (
            "value >= quantile(0.80)",
            ber >= ber.quantile(0.80),
            co2 >= co2.quantile(0.80),
        ),
    ]:
        cells = {
            "low_both_or_middle": int((~high_ber & ~high_co2).sum()),
            "high_both": int((high_ber & high_co2).sum()),
            "high_ber_not_high_co2": int((high_ber & ~high_co2).sum()),
            "high_co2_not_high_ber": int((~high_ber & high_co2).sum()),
        }
        all_match = all(cells[key] == CLAIMED_CELLS[key] for key in CLAIMED_CELLS)
        print(f"\nmethod: {method_name} -> {'MATCHES CLAIM' if all_match else 'does NOT match claim'}")
        for key, value in cells.items():
            print(f"  {key}: {value:,} (claimed {CLAIMED_CELLS[key]:,})")
        print(f"  marginal high-BER share: {float(high_ber.mean())*100:.4f}%  high-CO2 share: {float(high_co2.mean())*100:.4f}%")

    print("\n=== twin rates (signatures rebuilt from scratch) ===")
    def text(series: pd.Series) -> pd.Series:
        return series.astype("object").where(series.notna(), "Missing").astype(str)

    work = df.copy()
    age = pd.to_numeric(work["construction_age"], errors="coerce")
    work = work.loc[~(age < 0)].copy()
    years = pd.to_numeric(work["assessment_year"], errors="coerce")
    floor_rounded = pd.to_numeric(work["groundfloorarea_sq_m"], errors="coerce").round(0).astype("Int64").astype("string").fillna("Missing")
    yoc = pd.to_numeric(work["year_of_construction"], errors="coerce").round(0).astype("Int64").astype("string").fillna("Missing")
    base = [text(work["countyname"]), text(work["dwellingtypedescr"]), text(work["construction_period"])]
    fuels = [text(work["mainspaceheatingfuel"]), text(work["mainwaterheatingfuel"])]
    signatures = {
        "A": pd.concat(base + [floor_rounded.astype(object), *fuels], axis=1).astype(str).agg(" | ".join, axis=1),
        "B": pd.concat(base + [yoc.astype(object), floor_rounded.astype(object), *fuels], axis=1).astype(str).agg(" | ".join, axis=1),
        "C": pd.concat(base + [text(work["floor_area_band"]), *fuels], axis=1).astype(str).agg(" | ".join, axis=1),
    }
    is_train = years <= 2023
    is_test = years == 2025
    twin_flags = {}
    for name, key in signatures.items():
        train_keys = set(key.loc[is_train])
        has_twin = key.loc[is_test].isin(train_keys)
        twin_flags[name] = has_twin
        rate = float(has_twin.mean()) * 100
        verdict = "VERIFIED" if abs(rate - CLAIMED_TWIN_RATES[name]) <= 0.05 else "DISCREPANCY"
        print(f"[{verdict}] Signature {name} test twin rate: recomputed={rate:.4f}% claimed={CLAIMED_TWIN_RATES[name]}%")

    print("\n=== no-twin vs all-test recall@20 deltas (Signature A, top-20 targets) ===")
    predictions = pd.read_parquet(PREDICTIONS)
    flags_a = twin_flags["A"]  # indexed by cleaned-file position (test rows)
    joined = predictions.set_index("row_id_original").join(flags_a.rename("has_twin"), how="left")
    print(f"unmatched prediction rows after join: {int(joined['has_twin'].isna().sum())}")
    for target in ["high_ber_top_20_percent", "high_co2_top_20_percent"]:
        scores = joined[f"pred_proba_hgb_{target}"].to_numpy(dtype=float)
        y = joined[target].astype(int).to_numpy()
        def recall20(mask: np.ndarray) -> float:
            yy, ss = y[mask], scores[mask]
            k = int(math.ceil(len(yy) * 0.20))
            selected = np.argsort(-ss, kind="mergesort")[:k]
            return float(yy[selected].sum() / yy.sum())
        all_mask = np.ones(len(y), dtype=bool)
        no_twin_mask = ~joined["has_twin"].astype(bool).to_numpy()
        delta = recall20(no_twin_mask) - recall20(all_mask)
        verdict = "VERIFIED" if abs(delta) < 0.01 else "DISCREPANCY"
        print(f"[{verdict}] {target}: no-twin minus all-test recall@20 = {delta:+.4f} (claim: |delta| < 0.01)")

    print("\n=== E5: SHAP output files ===")
    for path in sorted(TABLES.glob("*shap*native_v1*.csv")):
        frame = pd.read_csv(path)
        print(f"\n{path.name} ({len(frame)} rows): columns={list(frame.columns)}")
        print(frame.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
