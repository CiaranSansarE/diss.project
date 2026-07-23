"""Fuel-excluded Model A sensitivity run (supervisor-requested).

Retrains HistGradientBoostingClassifier with the identical pipeline, temporal
split, persisted training thresholds and hyperparameters as script 17, but
using only FOUR features (main space-heating fuel and main water-heating fuel
dropped). BER targets act as controls. Reports 2025 test metrics side by side
with the saved six-feature results, plus grouped SHAP for the four-feature
CO2 top-20 model.

Thresholds are read from the persisted CSV and never recomputed. No existing
output is modified or overwritten.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
THRESHOLDS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"
BASELINE_METRICS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_classification_metrics_native_v1.csv"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
METRICS_OUT = TABLES_DIR / "fuel_excluded_model_a_test_metrics_native_v1.csv"
SHAP_OUT = TABLES_DIR / "fuel_excluded_shap_co2_top20_native_v1.csv"

RANDOM_STATE = 42
BACKGROUND_SAMPLE_SIZE = 1_000
SHAP_SAMPLE_SIZE = 5_000

SIX_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]
FOUR_FEATURES = ["countyname", "dwellingtypedescr", "construction_period", "groundfloorarea_sq_m"]
FOUR_CATEGORICAL = ["countyname", "dwellingtypedescr", "construction_period"]
FOUR_NUMERIC = ["groundfloorarea_sq_m"]

BINARY_TARGETS = [
    "high_ber_top_10_percent",
    "high_ber_top_20_percent",
    "high_co2_top_10_percent",
    "high_co2_top_20_percent",
]
TARGET_TO_CONTINUOUS = {
    "high_ber_top_10_percent": "berrating",
    "high_ber_top_20_percent": "berrating",
    "high_co2_top_10_percent": "co2rating",
    "high_co2_top_20_percent": "co2rating",
}
EXPECTED_MODELLING_ROWS = 1_151_173
EXPECTED_SPLITS = {"train": 855_030, "validation": 108_362, "test": 123_994, "sensitivity_holdout": 63_787}
EXPECTED_TRAIN_POSITIVES = {
    "high_ber_top_10_percent": 85_506,
    "high_ber_top_20_percent": 171_023,
    "high_co2_top_10_percent": 85_511,
    "high_co2_top_20_percent": 171_061,
}


def stop(message: str) -> None:
    raise SystemExit(f"SANITY CHECK FAILED - STOPPING: {message}")


def check_outputs_absent() -> None:
    for path in [METRICS_OUT, SHAP_OUT]:
        if path.exists():
            stop(f"output already exists, refusing to overwrite: {path}")


def load_modelling_view() -> pd.DataFrame:
    columns = SIX_FEATURES + ["berrating", "co2rating", "assessment_year", "construction_age"]
    df = pd.read_parquet(DATA_FILE, columns=columns)
    age = pd.to_numeric(df["construction_age"], errors="coerce")
    df = df.loc[~(age < 0)].copy()
    if len(df) != EXPECTED_MODELLING_ROWS:
        stop(f"modelling view {len(df):,} != {EXPECTED_MODELLING_ROWS:,}")

    for column in ["berrating", "co2rating", "groundfloorarea_sq_m", "assessment_year"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in FOUR_CATEGORICAL + ["mainspaceheatingfuel", "mainwaterheatingfuel"]:
        df[column] = df[column].astype("object").where(df[column].notna(), "Missing")

    years = df["assessment_year"]
    df["split"] = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    if df["split"].eq("excluded").any():
        stop("rows fell outside the split rules")
    counts = df["split"].value_counts().to_dict()
    for name, expected in EXPECTED_SPLITS.items():
        if counts.get(name) != expected:
            stop(f"split {name} = {counts.get(name):,} != {expected:,}")
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    thresholds = pd.read_csv(THRESHOLDS_FILE)
    for target in BINARY_TARGETS:
        value = thresholds.loc[thresholds["target_name"].eq(target), "threshold_value"]
        if value.empty:
            stop(f"missing persisted threshold for {target}")
        df[target] = (df[TARGET_TO_CONTINUOUS[target]] >= float(value.iloc[0])).astype(int)
        train_pos = int(df.loc[df["split"].eq("train"), target].sum())
        if train_pos != EXPECTED_TRAIN_POSITIVES[target]:
            stop(f"train positives for {target}: {train_pos:,} != {EXPECTED_TRAIN_POSITIVES[target]:,}")
    return df


def make_pipeline() -> Pipeline:
    """Identical to script 17's HGB spec, restricted to the four features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), FOUR_CATEGORICAL),
            ("numeric", SimpleImputer(strategy="median"), FOUR_NUMERIC),
        ]
    )
    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=42,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def top_fraction(y: np.ndarray, scores: np.ndarray, fraction: float) -> dict[str, float]:
    n = len(y)
    k = max(1, int(math.ceil(n * fraction)))
    order = np.argsort(-scores, kind="mergesort")
    selected = order[:k]
    captured = int(y[selected].sum())
    total = int(y.sum())
    suffix = "10" if np.isclose(fraction, 0.10) else "20"
    return {
        f"precision_at_top_{suffix}_percent": captured / k,
        f"recall_at_top_{suffix}_percent": captured / total if total else np.nan,
    }


def evaluate(y_true: pd.Series, scores: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true).astype(int)
    row = {
        "n_rows": len(y),
        "realised_positive_rate": float(y.mean()),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
    }
    row.update(top_fraction(y, scores, 0.10))
    row.update(top_fraction(y, scores, 0.20))
    return row


def load_baseline() -> pd.DataFrame:
    baseline = pd.read_csv(BASELINE_METRICS_FILE)
    return baseline.loc[
        baseline["split"].eq("test") & baseline["model_name"].eq("HistGradientBoostingClassifier")
    ].set_index("target_name")


def shap_for_co2_top20(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    import shap

    train = df.loc[df["split"].eq("train")]
    test = df.loc[df["split"].eq("test")]
    background = train.sample(n=BACKGROUND_SAMPLE_SIZE, random_state=RANDOM_STATE)
    explain = test.sample(n=SHAP_SAMPLE_SIZE, random_state=RANDOM_STATE)

    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    background_x = np.asarray(preprocess.transform(background[FOUR_FEATURES]), dtype=float)
    explain_x = np.asarray(preprocess.transform(explain[FOUR_FEATURES]), dtype=float)
    feature_names = FOUR_CATEGORICAL + FOUR_NUMERIC

    explainer = shap.TreeExplainer(estimator, data=background_x, feature_names=feature_names)
    try:
        explanation = explainer(explain_x)
        explainer_used = "TreeExplainer"
    except Exception as exc:
        if "Additivity check failed" not in str(exc):
            raise
        explanation = explainer(explain_x, check_additivity=False)
        explainer_used = "TreeExplainer_check_additivity_false"

    values = explanation.values if hasattr(explanation, "values") else np.asarray(explanation)
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[-1] == 2 else values[:, :, 0]
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(-mean_abs)
    rows = [
        {
            "model_target": "high_co2_top_20_percent",
            "feature_set": "four_features_fuel_excluded",
            "feature_name": feature_names[idx],
            "mean_abs_shap": float(mean_abs[idx]),
            "rank": rank,
            "split_explained": "test_2025",
            "sample_size": len(explain),
            "background_size": len(background),
            "explainer_used": explainer_used,
            "random_state": RANDOM_STATE,
        }
        for rank, idx in enumerate(order, start=1)
    ]
    return pd.DataFrame(rows)


def main() -> None:
    check_outputs_absent()
    df = load_modelling_view()
    df = add_targets(df)
    baseline = load_baseline()

    x_train = df.loc[df["split"].eq("train"), FOUR_FEATURES]
    x_test = df.loc[df["split"].eq("test"), FOUR_FEATURES]

    rows: list[dict[str, Any]] = []
    co2_top20_pipeline: Pipeline | None = None
    for target in BINARY_TARGETS:
        print(f"Training four-feature HGB for {target}")
        pipeline = make_pipeline()
        pipeline.fit(x_train, df.loc[df["split"].eq("train"), target])
        scores = pipeline.predict_proba(x_test)[:, 1]
        result = evaluate(df.loc[df["split"].eq("test"), target], scores)
        result["hgb_n_iter_fitted"] = int(pipeline.named_steps["model"].n_iter_)

        base = baseline.loc[target]
        row: dict[str, Any] = {"target_name": target, "split": "test"}
        for metric in [
            "average_precision",
            "roc_auc",
            "precision_at_top_10_percent",
            "recall_at_top_10_percent",
            "precision_at_top_20_percent",
            "recall_at_top_20_percent",
        ]:
            row[f"six_feature_{metric}"] = float(base[metric])
            row[f"four_feature_{metric}"] = result[metric]
            row[f"delta_{metric}"] = result[metric] - float(base[metric])
        row["n_rows"] = result["n_rows"]
        row["realised_positive_rate"] = result["realised_positive_rate"]
        row["hgb_n_iter_fitted"] = result["hgb_n_iter_fitted"]
        rows.append(row)

        if target == "high_co2_top_20_percent":
            co2_top20_pipeline = pipeline

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_OUT, index=False)
    print(f"Metrics saved: {METRICS_OUT}")

    if co2_top20_pipeline is None:
        stop("CO2 top-20 pipeline missing for SHAP step")
    shap_table = shap_for_co2_top20(co2_top20_pipeline, df)
    shap_table.to_csv(SHAP_OUT, index=False)
    print(f"SHAP table saved: {SHAP_OUT}")

    for _, row in metrics.iterrows():
        print(
            f"{row['target_name']}: PR-AUC {row['six_feature_average_precision']:.4f} -> "
            f"{row['four_feature_average_precision']:.4f} (delta {row['delta_average_precision']:+.4f}); "
            f"R@20 {row['six_feature_recall_at_top_20_percent']:.4f} -> "
            f"{row['four_feature_recall_at_top_20_percent']:.4f} "
            f"(delta {row['delta_recall_at_top_20_percent']:+.4f})"
        )
    print("FUEL_EXCLUDED_RUN_DONE")


if __name__ == "__main__":
    main()
