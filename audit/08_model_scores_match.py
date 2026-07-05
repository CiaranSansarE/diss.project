"""AUDIT D follow-up: do the saved joblib models reproduce the saved test scores?

Loads each saved HGB classifier, rebuilds the documented test-split feature frame from
the cleaned parquet, scores it, and compares to the stored pred_proba columns.
No training occurs.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
PREDICTIONS = ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"
MODELS = ROOT / "outputs" / "models"

FEATURES = ["countyname", "dwellingtypedescr", "construction_period", "groundfloorarea_sq_m",
            "mainspaceheatingfuel", "mainwaterheatingfuel"]
CATEGORICAL = [f for f in FEATURES if f != "groundfloorarea_sq_m"]
MODEL_FILES = {
    "high_ber_top_10_percent": "model_a_hgb_high_ber_top_10_native_v1.joblib",
    "high_ber_top_20_percent": "model_a_hgb_high_ber_top_20_native_v1.joblib",
    "high_co2_top_10_percent": "model_a_hgb_high_co2_top_10_native_v1.joblib",
    "high_co2_top_20_percent": "model_a_hgb_high_co2_top_20_native_v1.joblib",
}


def main() -> None:
    df = pd.read_parquet(CLEAN, columns=FEATURES + ["assessment_year", "construction_age"])
    df["row_id_original"] = df.index
    age = pd.to_numeric(df["construction_age"], errors="coerce")
    df = df.loc[~(age < 0)]
    years = pd.to_numeric(df["assessment_year"], errors="coerce")
    test = df.loc[years == 2025].copy()
    for column in CATEGORICAL:
        test[column] = test[column].astype("object").where(test[column].notna(), "Missing")
    test["groundfloorarea_sq_m"] = pd.to_numeric(test["groundfloorarea_sq_m"], errors="coerce")
    print(f"rebuilt test rows: {len(test):,}")

    stored = pd.read_parquet(PREDICTIONS).set_index("row_id_original")
    test = test.set_index("row_id_original")
    if not test.index.equals(stored.index):
        test = test.loc[stored.index]

    for target, filename in MODEL_FILES.items():
        model = joblib.load(MODELS / filename)
        scores = model.predict_proba(test[FEATURES])[:, 1]
        stored_scores = stored[f"pred_proba_hgb_{target}"].to_numpy()
        max_diff = float(np.max(np.abs(scores - stored_scores)))
        verdict = "VERIFIED" if max_diff < 1e-10 else ("CLOSE" if max_diff < 1e-6 else "DISCREPANCY")
        print(f"[{verdict}] {target}: max |rescored - stored| = {max_diff:.2e}")


if __name__ == "__main__":
    main()
