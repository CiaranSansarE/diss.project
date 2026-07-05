"""Rerun Model A restricted screening models on native_v1.

Model A is a low-information BER-based technical screening model. It uses only
six approved features and evaluates high modelled BER/DEAP energy and CO2 cases
as a screening task. This script does not modify the native cleaned parquet,
run SHAP, create the technical priority score, or build Model B.
"""

from __future__ import annotations

import gc
import inspect
import math
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        median_absolute_error,
        precision_score,
        r2_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    SKLEARN_AVAILABLE = True
except ModuleNotFoundError:
    SKLEARN_AVAILABLE = False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
OLD_XLSX_NOTES_FILE = PROJECT_ROOT / "reports" / "notes" / "model_a_screening_v1_notes.md"
OLD_XLSX_SUMMARY_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_model_comparison_summary_v1.csv"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
MODEL_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "model_outputs"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"
NOTES_FILE = NOTES_DIR / "model_a_screening_native_v1_notes.md"

MAIN_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]

CATEGORICAL_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]
NUMERIC_FEATURES = ["groundfloorarea_sq_m"]

CONTINUOUS_TARGETS = ["berrating", "co2rating"]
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
TARGET_QUANTILES = {
    "high_ber_top_10_percent": 0.90,
    "high_ber_top_20_percent": 0.80,
    "high_co2_top_10_percent": 0.90,
    "high_co2_top_20_percent": 0.80,
}
TARGET_SHORT_NAMES = {
    "high_ber_top_10_percent": "high_ber_top_10",
    "high_ber_top_20_percent": "high_ber_top_20",
    "high_co2_top_10_percent": "high_co2_top_10",
    "high_co2_top_20_percent": "high_co2_top_20",
}

CLASSIFICATION_MODEL_DISPLAY = {
    "dummy_prior": "DummyClassifier_prior",
    "logistic": "LogisticRegression",
    "hgb": "HistGradientBoostingClassifier",
}
REGRESSION_MODEL_DISPLAY = {
    "dummy_median": "DummyRegressor_median",
    "ridge": "Ridge",
    "hgb_reg": "HistGradientBoostingRegressor",
}

MODEL_FILE_KEYS = {
    "logistic": "logistic",
    "hgb": "hgb",
    "ridge": "ridge",
    "hgb_reg": "hgb_reg",
}

SPLITS = ["train", "validation", "test", "sensitivity_holdout"]
REPORT_SPLITS = ["validation", "test", "sensitivity_holdout"]


def ensure_dirs() -> None:
    """Create output folders."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def check_dependencies() -> bool:
    """Print a clear install note when scikit-learn/joblib is unavailable."""
    if SKLEARN_AVAILABLE:
        return True
    print("Missing modelling dependencies: scikit-learn and/or joblib.")
    print("Please install scikit-learn and joblib in the project environment.")
    return False


def require_file(path: Path) -> None:
    """Raise a clear error if a required input is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def percent(numerator: float, denominator: float) -> float:
    """Return percentage with zero-denominator protection."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Safely coerce a column to numeric."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def save_csv(df: pd.DataFrame, filename: str) -> Path:
    """Save a CSV table to outputs/tables."""
    path = TABLES_DIR / filename
    df.to_csv(path, index=False)
    return path


def format_bullets(items: list[str]) -> str:
    """Format note lines as markdown bullets."""
    if not items:
        return "- Not available"
    return "\n".join(f"- {item}" for item in items)


def format_float(value: Any, digits: int = 4) -> str:
    """Format numeric values safely for notes."""
    if pd.isna(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def load_modelling_view() -> tuple[pd.DataFrame, int, int]:
    """Load native_v1 and apply the conservative modelling exclusion."""
    require_file(DATA_FILE)
    columns = MAIN_FEATURES + CONTINUOUS_TARGETS + [
        "assessment_year",
        "construction_age",
        "flag_after_ber_scale_change",
    ]
    print(f"Loading native_v1 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE, columns=columns).copy()
    rows_before = len(df)
    df["row_id_original"] = df.index

    missing_required = [column for column in columns if column not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns in native_v1: {missing_required}")

    age = as_numeric(df, "construction_age")
    negative_age_count = int((age < 0).sum())
    df = df.loc[~(age < 0)].copy()

    df["berrating"] = as_numeric(df, "berrating")
    df["co2rating"] = as_numeric(df, "co2rating")
    df["groundfloorarea_sq_m"] = as_numeric(df, "groundfloorarea_sq_m")
    df["assessment_year"] = as_numeric(df, "assessment_year")
    df["construction_age"] = as_numeric(df, "construction_age")
    df["flag_after_ber_scale_change"] = df["flag_after_ber_scale_change"].fillna(False).astype(bool)

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype("object").where(df[column].notna(), "Missing")

    missing_target = df[CONTINUOUS_TARGETS].isna().any(axis=1)
    if missing_target.any():
        print(f"Warning: excluding {int(missing_target.sum()):,} rows with missing target values.")
        df = df.loc[~missing_target].copy()

    print(f"Rows before modelling exclusions: {rows_before:,}")
    print(f"Excluded construction_age < 0 rows: {negative_age_count:,}")
    print(f"Modelling rows after exclusions: {len(df):,}")
    return df, rows_before, negative_age_count


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Assign the native_v1 temporal split labels."""
    years = as_numeric(df, "assessment_year")
    df = df.copy()
    df["split"] = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    excluded = int(df["split"].eq("excluded").sum())
    if excluded:
        print(f"Warning: dropping {excluded:,} rows outside split rules.")
    return df.loc[~df["split"].eq("excluded")].copy()


def create_thresholds_and_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create training-derived binary targets and save threshold metadata."""
    train = df.loc[df["split"].eq("train")]
    if train.empty:
        raise ValueError("Training split is empty; cannot create Model A thresholds.")

    rows: list[dict[str, Any]] = []
    df = df.copy()
    for target_name in BINARY_TARGETS:
        continuous_target = TARGET_TO_CONTINUOUS[target_name]
        quantile = TARGET_QUANTILES[target_name]
        threshold = float(train[continuous_target].quantile(quantile))
        df[target_name] = (df[continuous_target] >= threshold).astype(int)
        train_target = df.loc[df["split"].eq("train"), target_name]
        rows.append(
            {
                "target_name": target_name,
                "continuous_source_target": continuous_target,
                "training_quantile": quantile,
                "threshold_value": threshold,
                "train_positive_count": int(train_target.sum()),
                "train_row_count": int(len(train_target)),
                "train_positive_rate": float(train_target.mean()),
                "threshold_rule": "threshold learned from training set only and applied unchanged to all other splits",
            }
        )

    thresholds = pd.DataFrame(rows)
    save_csv(thresholds, "model_a_train_thresholds_native_v1.csv")
    return df, thresholds


def create_split_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Create split counts and target prevalence table."""
    rows: list[dict[str, Any]] = []
    for split_name in SPLITS:
        split = df.loc[df["split"].eq(split_name)]
        row: dict[str, Any] = {
            "split": split_name,
            "row_count": len(split),
            "percent_of_modelling_view": percent(len(split), len(df)),
            "assessment_year_min": as_numeric(split, "assessment_year").min(),
            "assessment_year_max": as_numeric(split, "assessment_year").max(),
            "post_scale_change_count": int(split["flag_after_ber_scale_change"].sum()),
            "post_scale_change_percent": percent(split["flag_after_ber_scale_change"].sum(), len(split)),
        }
        for target_name in BINARY_TARGETS:
            row[f"{target_name}_positive_count"] = int(split[target_name].sum())
            row[f"{target_name}_positive_rate"] = float(split[target_name].mean()) if len(split) else np.nan
        rows.append(row)

    split_counts = pd.DataFrame(rows)
    save_csv(split_counts, "model_a_split_counts_native_v1.csv")
    return split_counts


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a version-compatible one-hot encoder."""
    kwargs: dict[str, Any] = {"handle_unknown": "ignore"}
    if "sparse_output" in inspect.signature(OneHotEncoder).parameters:
        kwargs["sparse_output"] = True
    else:
        kwargs["sparse"] = True
    return OneHotEncoder(**kwargs)


def make_logistic() -> LogisticRegression:
    """Create LogisticRegression with n_jobs when supported."""
    kwargs: dict[str, Any] = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42,
    }
    return LogisticRegression(**kwargs)


def linear_preprocessor() -> ColumnTransformer:
    """Preprocessor for LogisticRegression and Ridge."""
    return ColumnTransformer(
        transformers=[
            ("categorical", make_one_hot_encoder(), CATEGORICAL_FEATURES),
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_FEATURES,
            ),
        ]
    )


def hgb_preprocessor() -> ColumnTransformer:
    """Preprocessor for HistGradientBoosting models."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ]
    )


def classifier_specs() -> list[tuple[str, Any]]:
    """Return fresh classifier model specs."""
    return [
        ("dummy_prior", DummyClassifier(strategy="prior")),
        ("logistic", Pipeline(steps=[("preprocess", linear_preprocessor()), ("model", make_logistic())])),
        (
            "hgb",
            Pipeline(
                steps=[
                    ("preprocess", hgb_preprocessor()),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            max_iter=150,
                            learning_rate=0.08,
                            max_leaf_nodes=31,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]


def regressor_specs() -> list[tuple[str, Any]]:
    """Return fresh regressor model specs."""
    return [
        ("dummy_median", DummyRegressor(strategy="median")),
        ("ridge", Pipeline(steps=[("preprocess", linear_preprocessor()), ("model", Ridge())])),
        (
            "hgb_reg",
            Pipeline(
                steps=[
                    ("preprocess", hgb_preprocessor()),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            max_iter=150,
                            learning_rate=0.08,
                            max_leaf_nodes=31,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        ),
    ]


def get_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    """Return positive-class probability or decision score scaled to 0-1."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.shape[1] == 1:
            return np.zeros(len(x), dtype=float)
        return proba[:, 1]
    score = model.decision_function(x)
    score = np.asarray(score, dtype=float)
    if score.max() == score.min():
        return np.full(len(score), 0.5)
    return (score - score.min()) / (score.max() - score.min())


def safe_roc_auc(y_true: pd.Series, y_score: np.ndarray) -> float:
    """Return ROC-AUC or NaN if the split has one class."""
    y = np.asarray(y_true).astype(int)
    if len(np.unique(y)) < 2:
        return np.nan
    try:
        return float(roc_auc_score(y, y_score))
    except ValueError:
        return np.nan


def safe_average_precision(y_true: pd.Series, y_score: np.ndarray) -> float:
    """Return average precision or NaN if unavailable."""
    y = np.asarray(y_true).astype(int)
    try:
        return float(average_precision_score(y, y_score))
    except ValueError:
        return np.nan


def top_fraction_metrics(y_true: pd.Series, y_score: np.ndarray, fraction: float) -> dict[str, Any]:
    """Calculate top-fraction screening metrics."""
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    n_rows = len(y)
    selected_count = max(1, int(math.ceil(n_rows * fraction))) if n_rows else 0
    suffix = "10" if np.isclose(fraction, 0.10) else "20"

    if n_rows == 0:
        return {
            f"selected_count_top_{suffix}_percent": 0,
            f"positives_captured_top_{suffix}_percent": 0,
            f"precision_at_top_{suffix}_percent": np.nan,
            f"recall_at_top_{suffix}_percent": np.nan,
            f"lift_at_top_{suffix}_percent": np.nan,
        }

    order = np.argsort(-scores, kind="mergesort")
    selected = order[:selected_count]
    positives_captured = int(y[selected].sum())
    total_positives = int(y.sum())
    precision_at_k = positives_captured / selected_count if selected_count else np.nan
    recall_at_k = positives_captured / total_positives if total_positives else np.nan
    lift_at_k = recall_at_k / fraction if total_positives else np.nan

    return {
        f"selected_count_top_{suffix}_percent": selected_count,
        f"positives_captured_top_{suffix}_percent": positives_captured,
        f"precision_at_top_{suffix}_percent": precision_at_k,
        f"recall_at_top_{suffix}_percent": recall_at_k,
        f"lift_at_top_{suffix}_percent": lift_at_k,
    }


def screening_metrics(split_name: str, model_name: str, target_name: str, y_true: pd.Series, y_score: np.ndarray) -> dict[str, Any]:
    """Calculate top-10 and top-20 screening metrics."""
    y = np.asarray(y_true).astype(int)
    metrics: dict[str, Any] = {
        "split": split_name,
        "model_name": model_name,
        "target_name": target_name,
        "n_rows": len(y),
        "realised_positive_count": int(y.sum()),
        "realised_positive_rate": float(y.mean()) if len(y) else np.nan,
    }
    metrics.update(top_fraction_metrics(y_true, y_score, 0.10))
    metrics.update(top_fraction_metrics(y_true, y_score, 0.20))
    return metrics


def classification_metrics(split_name: str, model_name: str, target_name: str, y_true: pd.Series, y_score: np.ndarray) -> dict[str, Any]:
    """Calculate classification metrics with screening metrics included."""
    y = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= 0.5).astype(int)
    metrics: dict[str, Any] = {
        "split": split_name,
        "model_name": model_name,
        "target_name": target_name,
        "n_rows": len(y),
        "realised_positive_count": int(y.sum()),
        "realised_positive_rate": float(y.mean()) if len(y) else np.nan,
        "roc_auc": safe_roc_auc(y_true, y_score),
        "average_precision": safe_average_precision(y_true, y_score),
        "accuracy": float(accuracy_score(y, y_pred)) if len(y) else np.nan,
        "precision_default_threshold": float(precision_score(y, y_pred, zero_division=0)) if len(y) else np.nan,
        "recall_default_threshold": float(recall_score(y, y_pred, zero_division=0)) if len(y) else np.nan,
        "f1_default_threshold": float(f1_score(y, y_pred, zero_division=0)) if len(y) else np.nan,
    }
    metrics.update(top_fraction_metrics(y_true, y_score, 0.10))
    metrics.update(top_fraction_metrics(y_true, y_score, 0.20))
    return metrics


def regression_metrics(split_name: str, model_name: str, target_name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    """Calculate continuous regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "split": split_name,
        "model_name": model_name,
        "target_name": target_name,
        "n_rows": len(y_true),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "median_absolute_error": float(median_absolute_error(y_true, y_pred)),
    }


def regression_screening_metrics(
    split_name: str,
    model_name: str,
    continuous_target: str,
    y_actual_continuous: pd.Series,
    y_pred_score: np.ndarray,
    thresholds: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate continuous predictions as top-risk scores."""
    top10_target = "high_ber_top_10_percent" if continuous_target == "berrating" else "high_co2_top_10_percent"
    top20_target = "high_ber_top_20_percent" if continuous_target == "berrating" else "high_co2_top_20_percent"
    top10_threshold = float(thresholds.loc[thresholds["target_name"].eq(top10_target), "threshold_value"].iloc[0])
    top20_threshold = float(thresholds.loc[thresholds["target_name"].eq(top20_target), "threshold_value"].iloc[0])
    y_top10 = (pd.to_numeric(y_actual_continuous, errors="coerce") >= top10_threshold).astype(int)
    y_top20 = (pd.to_numeric(y_actual_continuous, errors="coerce") >= top20_threshold).astype(int)
    top10_metrics = top_fraction_metrics(y_top10, y_pred_score, 0.10)
    top20_metrics = top_fraction_metrics(y_top20, y_pred_score, 0.20)
    return {
        "split": split_name,
        "model_name": model_name,
        "continuous_target": continuous_target,
        "n_rows": len(y_actual_continuous),
        "training_threshold_top_10": top10_threshold,
        "training_threshold_top_20": top20_threshold,
        "actual_top_10_positive_count": int(y_top10.sum()),
        "actual_top_10_positive_rate": float(y_top10.mean()) if len(y_top10) else np.nan,
        "actual_top_20_positive_count": int(y_top20.sum()),
        "actual_top_20_positive_rate": float(y_top20.mean()) if len(y_top20) else np.nan,
        "precision_at_top_10_percent": top10_metrics["precision_at_top_10_percent"],
        "recall_at_top_10_percent": top10_metrics["recall_at_top_10_percent"],
        "lift_at_top_10_percent": top10_metrics["lift_at_top_10_percent"],
        "precision_at_top_20_percent": top20_metrics["precision_at_top_20_percent"],
        "recall_at_top_20_percent": top20_metrics["recall_at_top_20_percent"],
        "lift_at_top_20_percent": top20_metrics["lift_at_top_20_percent"],
        "selected_count_top_10_percent": top10_metrics["selected_count_top_10_percent"],
        "positives_captured_top_10_percent": top10_metrics["positives_captured_top_10_percent"],
        "selected_count_top_20_percent": top20_metrics["selected_count_top_20_percent"],
        "positives_captured_top_20_percent": top20_metrics["positives_captured_top_20_percent"],
    }


def save_features_used() -> pd.DataFrame:
    """Save the main Model A feature declaration."""
    rows = []
    for feature in MAIN_FEATURES:
        rows.append(
            {
                "feature_name": feature,
                "role": "main_model_a_feature",
                "feature_type": "numeric" if feature in NUMERIC_FEATURES else "categorical",
                "preprocessing_linear_models": "median imputation and scaling"
                if feature in NUMERIC_FEATURES
                else "explicit Missing category and one-hot encoding",
                "preprocessing_hgb_models": "median imputation"
                if feature in NUMERIC_FEATURES
                else "explicit Missing category and ordinal encoding",
                "leakage_risk": "low",
                "included_in_model_a_native_v1": "yes",
            }
        )
    table = pd.DataFrame(rows)
    save_csv(table, "model_a_features_used_native_v1.csv")
    return table


def create_encoding_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Create a feature encoding and missingness audit."""
    train = df.loc[df["split"].eq("train")]
    rows = []
    for feature in MAIN_FEATURES:
        series = train[feature]
        row = {
            "feature_name": feature,
            "feature_type": "numeric" if feature in NUMERIC_FEATURES else "categorical",
            "train_missing_count": int(series.isna().sum()),
            "train_missing_percent": percent(series.isna().sum(), len(train)),
            "train_unique_value_count": int(series.nunique(dropna=True)),
            "linear_model_encoding": "median imputation and scaling"
            if feature in NUMERIC_FEATURES
            else "OneHotEncoder(handle_unknown='ignore')",
            "hgb_model_encoding": "median imputation"
            if feature in NUMERIC_FEATURES
            else "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)",
            "category_values_if_categorical": ""
            if feature in NUMERIC_FEATURES
            else "; ".join(sorted(series.astype(str).dropna().unique().tolist())[:80]),
        }
        rows.append(row)
    table = pd.DataFrame(rows)
    save_csv(table, "model_a_encoding_audit_native_v1.csv")
    return table


def init_prediction_frame(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Create a prediction frame for test or 2026 holdout only."""
    subset = df.loc[df["split"].eq(split_name)].copy()
    keep_cols = (
        ["row_id_original", "split", "assessment_year", "flag_after_ber_scale_change"]
        + MAIN_FEATURES
        + CONTINUOUS_TARGETS
        + BINARY_TARGETS
    )
    return subset[keep_cols].reset_index(drop=True)


def save_model(model: Any, model_key: str, target_name: str, is_regression: bool = False) -> None:
    """Save fitted non-dummy models with native_v1 filenames."""
    if model_key not in MODEL_FILE_KEYS:
        return
    if is_regression:
        filename = f"model_a_{MODEL_FILE_KEYS[model_key]}_{target_name}_native_v1.joblib"
    else:
        filename = f"model_a_{MODEL_FILE_KEYS[model_key]}_{TARGET_SHORT_NAMES[target_name]}_native_v1.joblib"
    joblib.dump(model, MODELS_DIR / filename)


def fit_and_evaluate_classifiers(
    df: pd.DataFrame,
    prediction_frames: dict[str, pd.DataFrame],
    errors: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit all classifiers and evaluate all requested splits."""
    class_rows: list[dict[str, Any]] = []
    screening_rows: list[dict[str, Any]] = []
    scale_rows: list[dict[str, Any]] = []
    x_train = df.loc[df["split"].eq("train"), MAIN_FEATURES]

    for target_name in BINARY_TARGETS:
        print(f"\nTraining classification models for {target_name}")
        y_train = df.loc[df["split"].eq("train"), target_name]

        for model_key, model in classifier_specs():
            display = CLASSIFICATION_MODEL_DISPLAY[model_key]
            print(f"  Fitting {display}")
            try:
                model.fit(x_train, y_train)
                save_model(model, model_key, target_name, is_regression=False)

                for split_name in SPLITS:
                    split_mask = df["split"].eq(split_name)
                    x_split = df.loc[split_mask, MAIN_FEATURES]
                    y_split = df.loc[split_mask, target_name]
                    y_score = get_probability(model, x_split)
                    class_rows.append(classification_metrics(split_name, display, target_name, y_split, y_score))
                    screening_rows.append(screening_metrics(split_name, display, target_name, y_split, y_score))

                    if split_name in prediction_frames:
                        col = f"pred_proba_{model_key}_{target_name}"
                        prediction_frames[split_name][col] = y_score

                    if split_name == "sensitivity_holdout":
                        holdout_index = x_split.index
                        scale_flag = df.loc[holdout_index, "flag_after_ber_scale_change"]
                        scale_groups = {
                            "2026_pre_scale_change_or_unflagged": ~scale_flag,
                            "2026_post_scale_change": scale_flag,
                        }
                        for scale_group, subgroup_mask in scale_groups.items():
                            sub_positions = np.flatnonzero(np.asarray(subgroup_mask))
                            y_sub = y_split.iloc[sub_positions]
                            score_sub = y_score[sub_positions]
                            scale_row = classification_metrics(
                                scale_group, display, target_name, y_sub, score_sub
                            )
                            scale_row["scale_change_group"] = scale_group
                            scale_rows.append(scale_row)

            except Exception as exc:  # pragma: no cover - records runtime failures in output notes
                print(f"  ERROR: {display} failed for {target_name}: {exc}")
                errors.append(
                    {
                        "stage": "classification",
                        "model_name": display,
                        "target_name": target_name,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            finally:
                gc.collect()

    return pd.DataFrame(class_rows), pd.DataFrame(screening_rows), pd.DataFrame(scale_rows)


def fit_and_evaluate_regressors(
    df: pd.DataFrame,
    thresholds: pd.DataFrame,
    prediction_frames: dict[str, pd.DataFrame],
    errors: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit all regressors and evaluate continuous and screening metrics."""
    reg_rows: list[dict[str, Any]] = []
    reg_screen_rows: list[dict[str, Any]] = []
    x_train = df.loc[df["split"].eq("train"), MAIN_FEATURES]

    for target_name in CONTINUOUS_TARGETS:
        print(f"\nTraining regression models for {target_name}")
        y_train = df.loc[df["split"].eq("train"), target_name]

        for model_key, model in regressor_specs():
            display = REGRESSION_MODEL_DISPLAY[model_key]
            print(f"  Fitting {display}")
            try:
                model.fit(x_train, y_train)
                save_model(model, model_key, target_name, is_regression=True)

                for split_name in SPLITS:
                    split_mask = df["split"].eq(split_name)
                    x_split = df.loc[split_mask, MAIN_FEATURES]
                    y_split = df.loc[split_mask, target_name]
                    y_pred = np.asarray(model.predict(x_split), dtype=float)
                    reg_rows.append(regression_metrics(split_name, display, target_name, y_split, y_pred))
                    reg_screen_rows.append(
                        regression_screening_metrics(split_name, display, target_name, y_split, y_pred, thresholds)
                    )

                    if split_name in prediction_frames:
                        prediction_frames[split_name][f"pred_{model_key}_{target_name}"] = y_pred

            except Exception as exc:  # pragma: no cover - records runtime failures in output notes
                print(f"  ERROR: {display} failed for {target_name}: {exc}")
                errors.append(
                    {
                        "stage": "regression",
                        "model_name": display,
                        "target_name": target_name,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
            finally:
                gc.collect()

    return pd.DataFrame(reg_rows), pd.DataFrame(reg_screen_rows)


def save_metric_tables(
    classification_metrics_df: pd.DataFrame,
    screening_metrics_df: pd.DataFrame,
    regression_metrics_df: pd.DataFrame,
    regression_screening_df: pd.DataFrame,
    scale_change_metrics_df: pd.DataFrame,
) -> None:
    """Save all metric tables with native_v1 names."""
    save_csv(classification_metrics_df, "model_a_classification_metrics_native_v1.csv")
    save_csv(screening_metrics_df, "model_a_screening_metrics_native_v1.csv")
    save_csv(regression_metrics_df, "model_a_regression_metrics_native_v1.csv")
    save_csv(regression_screening_df, "model_a_regression_screening_metrics_native_v1.csv")
    save_csv(scale_change_metrics_df, "model_a_2026_pre_post_scale_change_metrics_native_v1.csv")


def save_predictions(prediction_frames: dict[str, pd.DataFrame]) -> None:
    """Save test and 2026 holdout predictions only."""
    prediction_frames["test"].to_parquet(
        MODEL_OUTPUTS_DIR / "model_a_test_predictions_native_v1.parquet",
        index=False,
    )
    prediction_frames["sensitivity_holdout"].to_parquet(
        MODEL_OUTPUTS_DIR / "model_a_2026_holdout_predictions_native_v1.parquet",
        index=False,
    )


def create_model_comparison_summary(
    classification_metrics_df: pd.DataFrame,
    regression_metrics_df: pd.DataFrame,
    scale_change_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create a concise model comparison and selection summary."""
    rows: list[dict[str, Any]] = []

    validation = classification_metrics_df.loc[classification_metrics_df["split"].eq("validation")]
    for target_name in BINARY_TARGETS:
        target_validation = validation.loc[validation["target_name"].eq(target_name)].copy()
        if target_validation.empty:
            continue

        metric_specs = [
            ("best_validation_pr_auc", "average_precision"),
            ("best_validation_precision_at_top_20", "precision_at_top_20_percent"),
            ("best_validation_recall_at_top_20", "recall_at_top_20_percent"),
            ("best_validation_roc_auc", "roc_auc"),
        ]
        for summary_type, metric in metric_specs:
            best = target_validation.sort_values(metric, ascending=False).iloc[0]
            rows.append(
                {
                    "summary_type": summary_type,
                    "target_name": target_name,
                    "selected_model": best["model_name"],
                    "reported_split": "validation",
                    "selection_metric": metric,
                    "selection_metric_value": best[metric],
                    "realised_positive_rate": best["realised_positive_rate"],
                    "roc_auc": best["roc_auc"],
                    "average_precision": best["average_precision"],
                    "precision_at_top_10_percent": best["precision_at_top_10_percent"],
                    "recall_at_top_10_percent": best["recall_at_top_10_percent"],
                    "precision_at_top_20_percent": best["precision_at_top_20_percent"],
                    "recall_at_top_20_percent": best["recall_at_top_20_percent"],
                    "lift_at_top_10_percent": best["lift_at_top_10_percent"],
                    "lift_at_top_20_percent": best["lift_at_top_20_percent"],
                }
            )

        selected = target_validation.sort_values(
            ["average_precision", "precision_at_top_20_percent", "recall_at_top_20_percent", "roc_auc"],
            ascending=False,
        ).iloc[0]
        for split_name in REPORT_SPLITS:
            selected_row = classification_metrics_df.loc[
                classification_metrics_df["split"].eq(split_name)
                & classification_metrics_df["target_name"].eq(target_name)
                & classification_metrics_df["model_name"].eq(selected["model_name"])
            ]
            if selected_row.empty:
                continue
            selected_row = selected_row.iloc[0]
            rows.append(
                {
                    "summary_type": "selected_by_validation_pr_auc",
                    "target_name": target_name,
                    "selected_model": selected["model_name"],
                    "reported_split": split_name,
                    "selection_metric": "average_precision",
                    "selection_metric_value": selected["average_precision"],
                    "realised_positive_rate": selected_row["realised_positive_rate"],
                    "roc_auc": selected_row["roc_auc"],
                    "average_precision": selected_row["average_precision"],
                    "precision_at_top_10_percent": selected_row["precision_at_top_10_percent"],
                    "recall_at_top_10_percent": selected_row["recall_at_top_10_percent"],
                    "precision_at_top_20_percent": selected_row["precision_at_top_20_percent"],
                    "recall_at_top_20_percent": selected_row["recall_at_top_20_percent"],
                    "lift_at_top_10_percent": selected_row["lift_at_top_10_percent"],
                    "lift_at_top_20_percent": selected_row["lift_at_top_20_percent"],
                }
            )

            if split_name == "sensitivity_holdout" and not scale_change_metrics_df.empty:
                for scale_group in ["2026_pre_scale_change_or_unflagged", "2026_post_scale_change"]:
                    scale_row = scale_change_metrics_df.loc[
                        scale_change_metrics_df["scale_change_group"].eq(scale_group)
                        & scale_change_metrics_df["target_name"].eq(target_name)
                        & scale_change_metrics_df["model_name"].eq(selected["model_name"])
                    ]
                    if not scale_row.empty:
                        scale_row = scale_row.iloc[0]
                        rows.append(
                            {
                                "summary_type": "selected_by_validation_pr_auc_2026_scale_group",
                                "target_name": target_name,
                                "selected_model": selected["model_name"],
                                "reported_split": scale_group,
                                "selection_metric": "average_precision",
                                "selection_metric_value": selected["average_precision"],
                                "realised_positive_rate": scale_row["realised_positive_rate"],
                                "roc_auc": scale_row["roc_auc"],
                                "average_precision": scale_row["average_precision"],
                                "precision_at_top_10_percent": scale_row["precision_at_top_10_percent"],
                                "recall_at_top_10_percent": scale_row["recall_at_top_10_percent"],
                                "precision_at_top_20_percent": scale_row["precision_at_top_20_percent"],
                                "recall_at_top_20_percent": scale_row["recall_at_top_20_percent"],
                                "lift_at_top_10_percent": scale_row["lift_at_top_10_percent"],
                                "lift_at_top_20_percent": scale_row["lift_at_top_20_percent"],
                            }
                        )

    validation_reg = regression_metrics_df.loc[regression_metrics_df["split"].eq("validation")]
    for target_name in CONTINUOUS_TARGETS:
        target_validation = validation_reg.loc[validation_reg["target_name"].eq(target_name)].copy()
        if target_validation.empty:
            continue
        best = target_validation.sort_values("r2", ascending=False).iloc[0]
        for split_name in REPORT_SPLITS:
            split_row = regression_metrics_df.loc[
                regression_metrics_df["split"].eq(split_name)
                & regression_metrics_df["target_name"].eq(target_name)
                & regression_metrics_df["model_name"].eq(best["model_name"])
            ]
            if split_row.empty:
                continue
            split_row = split_row.iloc[0]
            rows.append(
                {
                    "summary_type": "best_validation_regression_model_by_target",
                    "target_name": target_name,
                    "selected_model": best["model_name"],
                    "reported_split": split_name,
                    "selection_metric": "r2",
                    "selection_metric_value": best["r2"],
                    "r2": split_row["r2"],
                    "mae": split_row["mae"],
                    "rmse": split_row["rmse"],
                    "median_absolute_error": split_row["median_absolute_error"],
                }
            )

    summary = pd.DataFrame(rows)
    save_csv(summary, "model_a_model_comparison_summary_native_v1.csv")
    return summary


def plot_metric_bar(df: pd.DataFrame, filename: str, split_name: str, metric: str, title: str) -> None:
    """Create a simple metric comparison bar chart."""
    if df.empty or metric not in df.columns:
        return
    subset = df.loc[df["split"].eq(split_name)].dropna(subset=[metric]).copy()
    if subset.empty:
        return
    subset["label"] = subset["target_name"].astype(str) + "\n" + subset["model_name"].astype(str)
    plt.figure(figsize=(13, 6))
    plt.bar(subset["label"], subset[metric])
    plt.title(title)
    plt.ylabel(metric)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def plot_precision_recall(df: pd.DataFrame, filename: str, split_name: str, title: str) -> None:
    """Plot precision@20 and recall@20 side by side for each model-target pair."""
    subset = df.loc[df["split"].eq(split_name)].copy()
    if subset.empty:
        return
    subset["label"] = subset["target_name"].astype(str) + "\n" + subset["model_name"].astype(str)
    x = np.arange(len(subset))
    width = 0.38
    plt.figure(figsize=(14, 6))
    plt.bar(x - width / 2, subset["precision_at_top_20_percent"], width, label="precision@20")
    plt.bar(x + width / 2, subset["recall_at_top_20_percent"], width, label="recall@20")
    plt.title(title)
    plt.ylabel("Metric value")
    plt.xticks(x, subset["label"], rotation=90)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def plot_regression_r2(regression_metrics_df: pd.DataFrame) -> None:
    """Create validation R2 comparison plot."""
    subset = regression_metrics_df.loc[regression_metrics_df["split"].eq("validation")].dropna(subset=["r2"]).copy()
    if subset.empty:
        return
    subset["label"] = subset["target_name"].astype(str) + "\n" + subset["model_name"].astype(str)
    plt.figure(figsize=(9, 5))
    plt.bar(subset["label"], subset["r2"])
    plt.title("Model A native_v1 validation R2 comparison")
    plt.ylabel("r2")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_a_regression_r2_comparison_native_v1.png", dpi=160)
    plt.close()


def plot_2026_pre_post(scale_change_metrics_df: pd.DataFrame, comparison_summary: pd.DataFrame) -> None:
    """Create a 2026 pre/post selected-model performance figure."""
    selected = comparison_summary.loc[
        comparison_summary["summary_type"].eq("selected_by_validation_pr_auc_2026_scale_group")
    ].copy()
    if selected.empty:
        return
    selected["label"] = selected["target_name"].astype(str) + "\n" + selected["reported_split"].astype(str)
    plt.figure(figsize=(12, 6))
    plt.bar(selected["label"], selected["recall_at_top_20_percent"])
    plt.title("Model A native_v1 2026 pre/post scale-change recall@20")
    plt.ylabel("recall@20")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_a_2026_pre_post_performance_native_v1.png", dpi=160)
    plt.close()


def create_figures(
    classification_metrics_df: pd.DataFrame,
    regression_metrics_df: pd.DataFrame,
    scale_change_metrics_df: pd.DataFrame,
    comparison_summary: pd.DataFrame,
) -> None:
    """Create requested model-comparison figures."""
    plot_precision_recall(
        classification_metrics_df,
        "model_a_validation_precision_recall_comparison_native_v1.png",
        "validation",
        "Model A native_v1 validation precision@20 and recall@20",
    )
    plot_precision_recall(
        classification_metrics_df,
        "model_a_test_precision_recall_comparison_native_v1.png",
        "test",
        "Model A native_v1 test precision@20 and recall@20",
    )
    plot_metric_bar(
        classification_metrics_df,
        "model_a_validation_roc_auc_comparison_native_v1.png",
        "validation",
        "roc_auc",
        "Model A native_v1 validation ROC-AUC comparison",
    )
    plot_metric_bar(
        classification_metrics_df,
        "model_a_validation_pr_auc_comparison_native_v1.png",
        "validation",
        "average_precision",
        "Model A native_v1 validation PR-AUC comparison",
    )
    plot_regression_r2(regression_metrics_df)
    plot_2026_pre_post(scale_change_metrics_df, comparison_summary)


def best_validation_metric_lines(comparison_summary: pd.DataFrame) -> list[str]:
    """Format best validation models by requested metrics."""
    rows = comparison_summary.loc[comparison_summary["summary_type"].str.startswith("best_validation_")].copy()
    rows = rows.loc[rows["target_name"].isin(BINARY_TARGETS)]
    lines = []
    for target_name in BINARY_TARGETS:
        target_rows = rows.loc[rows["target_name"].eq(target_name)]
        pieces = []
        for _, row in target_rows.iterrows():
            metric = row["selection_metric"]
            pieces.append(f"{metric}: {row['selected_model']} ({format_float(row['selection_metric_value'])})")
        if pieces:
            lines.append(f"`{target_name}`: " + "; ".join(pieces))
    return lines


def selected_test_lines(comparison_summary: pd.DataFrame) -> list[str]:
    """Format selected model test results for notes."""
    rows = comparison_summary.loc[
        comparison_summary["summary_type"].eq("selected_by_validation_pr_auc")
        & comparison_summary["reported_split"].eq("test")
    ].copy()
    lines = []
    for _, row in rows.iterrows():
        lines.append(
            f"`{row['target_name']}` using {row['selected_model']}: "
            f"prevalence={format_float(row['realised_positive_rate'])}, "
            f"precision@10={format_float(row['precision_at_top_10_percent'])}, "
            f"recall@10={format_float(row['recall_at_top_10_percent'])}, "
            f"precision@20={format_float(row['precision_at_top_20_percent'])}, "
            f"recall@20={format_float(row['recall_at_top_20_percent'])}, "
            f"PR-AUC={format_float(row['average_precision'])}, "
            f"ROC-AUC={format_float(row['roc_auc'])}"
        )
    return lines


def holdout_lines(comparison_summary: pd.DataFrame) -> list[str]:
    """Format 2026 holdout selected model results."""
    rows = comparison_summary.loc[
        comparison_summary["summary_type"].eq("selected_by_validation_pr_auc")
        & comparison_summary["reported_split"].eq("sensitivity_holdout")
    ].copy()
    lines = []
    for _, row in rows.iterrows():
        lines.append(
            f"`{row['target_name']}` using {row['selected_model']}: "
            f"precision@20={format_float(row['precision_at_top_20_percent'])}, "
            f"recall@20={format_float(row['recall_at_top_20_percent'])}, "
            f"PR-AUC={format_float(row['average_precision'])}, "
            f"ROC-AUC={format_float(row['roc_auc'])}"
        )
    return lines


def scale_change_lines(comparison_summary: pd.DataFrame) -> tuple[list[str], str]:
    """Format 2026 pre/post selected model results and materiality note."""
    rows = comparison_summary.loc[
        comparison_summary["summary_type"].eq("selected_by_validation_pr_auc_2026_scale_group")
    ].copy()
    lines = []
    max_recall_diff = 0.0
    for target_name in BINARY_TARGETS:
        target_rows = rows.loc[rows["target_name"].eq(target_name)]
        pre = target_rows.loc[target_rows["reported_split"].eq("2026_pre_scale_change_or_unflagged")]
        post = target_rows.loc[target_rows["reported_split"].eq("2026_post_scale_change")]
        if pre.empty or post.empty:
            continue
        pre_row = pre.iloc[0]
        post_row = post.iloc[0]
        recall_diff = abs(float(pre_row["recall_at_top_20_percent"]) - float(post_row["recall_at_top_20_percent"]))
        max_recall_diff = max(max_recall_diff, recall_diff)
        lines.append(
            f"`{target_name}`: pre recall@20={format_float(pre_row['recall_at_top_20_percent'])}, "
            f"post recall@20={format_float(post_row['recall_at_top_20_percent'])}, "
            f"pre PR-AUC={format_float(pre_row['average_precision'])}, "
            f"post PR-AUC={format_float(post_row['average_precision'])}"
        )
    note = (
        "Performance appears materially different on the simple pre/post recall@20 comparison."
        if max_recall_diff >= 0.05
        else "Performance does not appear materially different on the simple pre/post recall@20 comparison."
    )
    return lines, note


def regression_result_lines(comparison_summary: pd.DataFrame) -> list[str]:
    """Format selected regression test results."""
    rows = comparison_summary.loc[
        comparison_summary["summary_type"].eq("best_validation_regression_model_by_target")
        & comparison_summary["reported_split"].eq("test")
    ].copy()
    lines = []
    for _, row in rows.iterrows():
        lines.append(
            f"`{row['target_name']}` best validation model {row['selected_model']}: "
            f"test R2={format_float(row['r2'])}, MAE={format_float(row['mae'])}, RMSE={format_float(row['rmse'])}"
        )
    return lines


def threshold_lines(thresholds: pd.DataFrame) -> list[str]:
    """Format threshold values for notes."""
    return [
        f"`{row['target_name']}`: {row['threshold_value']:.4f} "
        f"(training positive rate {row['train_positive_rate']:.4f})"
        for _, row in thresholds.iterrows()
    ]


def split_lines(split_counts: pd.DataFrame) -> list[str]:
    """Format split counts for notes."""
    return [
        f"{row['split']}: {int(row['row_count']):,} rows ({row['percent_of_modelling_view']:.2f}%)"
        for _, row in split_counts.iterrows()
    ]


def compare_with_old_xlsx(comparison_summary: pd.DataFrame) -> str:
    """Create a short comparison note if old xlsx results exist."""
    if not OLD_XLSX_SUMMARY_FILE.exists():
        return "Previous xlsx-based model summary was not found, so no direct metric comparison is included."
    try:
        old = pd.read_csv(OLD_XLSX_SUMMARY_FILE)
        native_test = comparison_summary.loc[
            comparison_summary["summary_type"].eq("selected_by_validation_pr_auc")
            & comparison_summary["reported_split"].eq("test")
        ]
        old_test = old.loc[
            old["summary_type"].eq("best_validation_screening_model_by_binary_target")
            & old["reported_split"].eq("test")
        ]
        lines = []
        for target_name in BINARY_TARGETS:
            native_row = native_test.loc[native_test["target_name"].eq(target_name)]
            old_row = old_test.loc[old_test["target_name"].eq(target_name)]
            if native_row.empty or old_row.empty:
                continue
            native_row = native_row.iloc[0]
            old_row = old_row.iloc[0]
            delta_recall20 = float(native_row["recall_at_top_20_percent"]) - float(old_row["recall_at_top_20_percent"])
            delta_roc = float(native_row["roc_auc"]) - float(old_row["roc_auc"])
            lines.append(
                f"`{target_name}`: native test recall@20 minus xlsx proof-of-process = {delta_recall20:.4f}; "
                f"ROC-AUC difference = {delta_roc:.4f}"
            )
        if lines:
            return "\n".join(f"- {line}" for line in lines)
    except Exception:
        return "Previous xlsx-based model summary was found but could not be parsed reliably."
    return "Previous xlsx results are available, but no matching selected test rows were found for direct comparison."


def write_notes(
    rows_before: int,
    negative_age_count: int,
    df: pd.DataFrame,
    split_counts: pd.DataFrame,
    thresholds: pd.DataFrame,
    comparison_summary: pd.DataFrame,
    errors: list[dict[str, Any]],
) -> None:
    """Write Model A native_v1 notes."""
    error_lines = (
        [f"{err['stage']} | {err['model_name']} | {err['target_name']}: {err['error']}" for err in errors]
        if errors
        else ["None"]
    )
    scale_lines, scale_note = scale_change_lines(comparison_summary)
    notes = f"""# Model A Screening Native V1 Notes

## 1. Purpose

This reruns Model A on the full native SEAI text-source dataset after the Excel truncation issue was discovered. The previous xlsx-based Model A results are proof-of-process only.

## 2. Dataset and Modelling View

- Input dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Rows before modelling exclusions: {rows_before:,}
- `construction_age < 0` exclusions: {negative_age_count:,}
- Final modelling rows: {len(df):,}
- 2026 is treated as a sensitivity holdout.

Split counts:

{format_bullets(split_lines(split_counts))}

## 3. Feature Set

Main Model A features:

{format_bullets([f'`{feature}`' for feature in MAIN_FEATURES])}

High-leakage variables and detailed BER technical inputs are excluded because Model A is a restricted low-information screening model. It does not use `energyrating`, `berrating`, `co2rating`, EPC/CPC, delivered-energy components, primary-energy components, CO2 components, U-values, efficiencies, renewable output fields, `ventilationmethod`, year variables, `floor_area_band`, or `purposeofrating` as main predictors.

## 4. Target Construction

Training-derived thresholds:

{format_bullets(threshold_lines(thresholds))}

Thresholds were learned from the training set only and applied unchanged to validation, test and 2026 holdout.

## 5. Primary Metrics

The primary task is high-priority top-risk screening. Realised prevalence, precision@10, precision@20, recall@10, recall@20, PR-AUC and ROC-AUC are central. Lift is reported as a targeting communication metric, but it is not independent from recall at a fixed selected fraction.

## 6. Main Validation Results

Best validation model for each target by PR-AUC, precision@20, recall@20 and ROC-AUC:

{format_bullets(best_validation_metric_lines(comparison_summary))}

## 7. Main Test Results

Selected models are chosen by validation PR-AUC, with screening metrics reported on the test set:

{format_bullets(selected_test_lines(comparison_summary))}

## 8. 2026 Holdout and Scale-Change Sensitivity

Overall 2026 holdout selected-model results:

{format_bullets(holdout_lines(comparison_summary))}

2026 pre/post 24 May 2026 scale-change comparison:

{format_bullets(scale_lines)}

{scale_note}

## 9. Regression Results

Regression is secondary and is included for calibration and context:

{format_bullets(regression_result_lines(comparison_summary))}

## 10. Comparison With Previous XLSX-Based Proof-Of-Process Results

{compare_with_old_xlsx(comparison_summary)}

## 11. Interpretation Caution

Model A screens for high modelled BER/DEAP energy and CO2 cases. It does not predict actual household energy use. It does not estimate actual retrofit savings. It does not include cost or equity. BER/CO2 outcomes are modelled asset-performance outputs.

## 12. Next Step

If results are stable, rerun SHAP on the selected native_v1 HGB models, then proceed to duplicate feature-twin leakage check, outlier sensitivity, and technical priority score.

## Runtime Errors Or Skipped Models

{format_bullets(error_lines)}
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_final_summary(
    df: pd.DataFrame,
    split_counts: pd.DataFrame,
    thresholds: pd.DataFrame,
    comparison_summary: pd.DataFrame,
) -> None:
    """Print final terminal summary."""
    print("\nModel A native_v1 complete.")
    print(f"Modelling rows: {len(df):,}")

    print("\nSplit counts:")
    for _, row in split_counts.iterrows():
        print(f"- {row['split']}: {int(row['row_count']):,}")

    print("\nTraining thresholds:")
    for _, row in thresholds.iterrows():
        print(f"- {row['target_name']}: {row['threshold_value']:.4f}")

    print("\nBest validation models:")
    for line in best_validation_metric_lines(comparison_summary):
        print(f"- {line}")

    print("\nSelected test results:")
    for line in selected_test_lines(comparison_summary):
        print(f"- {line}")

    print("\n2026 pre/post summary:")
    scale_lines_out, scale_note = scale_change_lines(comparison_summary)
    for line in scale_lines_out:
        print(f"- {line}")
    print(f"- {scale_note}")

    print(f"\nNotes path: {NOTES_FILE}")


def main() -> None:
    """Run Model A native_v1."""
    ensure_dirs()
    if not check_dependencies():
        return

    save_features_used()
    df, rows_before, negative_age_count = load_modelling_view()
    df = assign_splits(df)
    df, thresholds = create_thresholds_and_targets(df)
    split_counts = create_split_counts(df)
    create_encoding_audit(df)

    prediction_frames = {
        "test": init_prediction_frame(df, "test"),
        "sensitivity_holdout": init_prediction_frame(df, "sensitivity_holdout"),
    }
    errors: list[dict[str, Any]] = []

    classification_metrics_df, screening_metrics_df, scale_change_metrics_df = fit_and_evaluate_classifiers(
        df, prediction_frames, errors
    )
    regression_metrics_df, regression_screening_df = fit_and_evaluate_regressors(
        df, thresholds, prediction_frames, errors
    )

    save_metric_tables(
        classification_metrics_df,
        screening_metrics_df,
        regression_metrics_df,
        regression_screening_df,
        scale_change_metrics_df,
    )
    save_predictions(prediction_frames)
    comparison_summary = create_model_comparison_summary(
        classification_metrics_df,
        regression_metrics_df,
        scale_change_metrics_df,
    )
    create_figures(classification_metrics_df, regression_metrics_df, scale_change_metrics_df, comparison_summary)
    write_notes(rows_before, negative_age_count, df, split_counts, thresholds, comparison_summary, errors)
    print_final_summary(df, split_counts, thresholds, comparison_summary)


if __name__ == "__main__":
    main()
