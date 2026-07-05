"""Train Model A restricted screening models.

Model A is a low-information BER-based technical screening model. It uses only
the approved main features and evaluates high-priority top-risk screening as the
primary task. Continuous regression is secondary.

This script does not modify the raw Excel workbook, canonical Parquet extract,
or cleaned v2 dataset. It does not run SHAP and does not build Model B.
"""

from __future__ import annotations

import gc
import inspect
import math
import sys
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
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
FEATURE_WHITELIST_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_final_feature_whitelist_v2.csv"
TARGET_HIERARCHY_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_target_hierarchy_v1.csv"
REVIEW_NOTES_FILE = PROJECT_ROOT / "reports" / "notes" / "review_before_model_a_training.md"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
MODEL_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "model_outputs"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

NOTES_FILE = NOTES_DIR / "model_a_screening_v1_notes.md"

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
REG_TARGET_SHORT_NAMES = {"berrating": "berrating", "co2rating": "co2rating"}

SPLIT_RULES = {
    "train": "assessment_year <= 2023",
    "validation": "assessment_year == 2024",
    "test": "assessment_year == 2025",
    "sensitivity_holdout": "assessment_year == 2026",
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
    print("Please run:")
    print("pip install scikit-learn joblib")
    return False


def require_inputs() -> None:
    """Validate required input files."""
    for path in [DATA_FILE, FEATURE_WHITELIST_FILE, TARGET_HIERARCHY_FILE, REVIEW_NOTES_FILE]:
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


def load_modelling_view() -> pd.DataFrame:
    """Load cleaned v2 and create the conservative modelling view."""
    print(f"Loading cleaned v2 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    df = df.copy()
    df["row_id_original"] = df.index

    missing_required = [col for col in MAIN_FEATURES + CONTINUOUS_TARGETS + ["assessment_year", "construction_age"] if col not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns in cleaned v2: {missing_required}")

    before = len(df)
    construction_age = as_numeric(df, "construction_age")
    df = df.loc[~(construction_age < 0)].copy()
    after = len(df)
    print(f"Excluded construction_age < 0 rows: {before - after:,}")
    print(f"Modelling rows after exclusions: {after:,}")
    return df


def validate_feature_whitelist() -> pd.DataFrame:
    """Load and validate the final Model A feature whitelist."""
    whitelist = pd.read_csv(FEATURE_WHITELIST_FILE)
    active = whitelist.loc[whitelist["role"].eq("main"), "feature_name"].astype(str).tolist()
    if active != MAIN_FEATURES:
        raise ValueError(
            "Final Model A whitelist does not match expected main features. "
            f"Expected {MAIN_FEATURES}; got {active}"
        )
    high_leakage_in_main = whitelist.loc[
        whitelist["role"].eq("main") & whitelist["leakage_risk"].astype(str).str.lower().eq("high"),
        "feature_name",
    ].tolist()
    if high_leakage_in_main:
        raise ValueError(f"High-leakage features found in main Model A features: {high_leakage_in_main}")
    return whitelist


def apply_missing_value_policy(df: pd.DataFrame) -> pd.DataFrame:
    """Make categorical missing values explicit before pipeline processing."""
    df = df.copy()
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object").where(df[col].notna(), "Missing")
    df["groundfloorarea_sq_m"] = as_numeric(df, "groundfloorarea_sq_m")
    df["berrating"] = as_numeric(df, "berrating")
    df["co2rating"] = as_numeric(df, "co2rating")
    df["assessment_year"] = as_numeric(df, "assessment_year")
    return df


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Assign temporal split labels."""
    df = df.copy()
    years = as_numeric(df, "assessment_year")
    df["split"] = np.select(
        [
            years <= 2023,
            years == 2024,
            years == 2025,
            years == 2026,
        ],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    excluded = int((df["split"] == "excluded").sum())
    if excluded:
        print(f"Warning: {excluded:,} rows are outside the temporal split rules and will be ignored.")
    return df.loc[df["split"] != "excluded"].copy()


def create_thresholds_and_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create top-risk targets using training thresholds only."""
    train = df.loc[df["split"] == "train"]
    rows: list[dict[str, Any]] = []
    df = df.copy()
    for target_name in BINARY_TARGETS:
        continuous_target = TARGET_TO_CONTINUOUS[target_name]
        quantile = TARGET_QUANTILES[target_name]
        threshold = float(train[continuous_target].quantile(quantile))
        df[target_name] = (df[continuous_target] >= threshold).astype(int)
        train_positive_count = int(df.loc[df["split"] == "train", target_name].sum())
        rows.append(
            {
                "target_name": target_name,
                "continuous_source_target": continuous_target,
                "training_quantile": quantile,
                "threshold_value": threshold,
                "train_positive_count": train_positive_count,
                "train_positive_rate": train_positive_count / len(train),
                "note": "Threshold learned from training set only and applied unchanged to validation/test/holdout.",
            }
        )
    thresholds = pd.DataFrame(rows)
    thresholds.to_csv(TABLES_DIR / "model_a_train_thresholds_v1.csv", index=False)
    return df, thresholds


def create_split_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Save modelling split counts after exclusions."""
    rows: list[dict[str, Any]] = []
    for split_name in ["train", "validation", "test", "sensitivity_holdout"]:
        subset = df.loc[df["split"] == split_name]
        rows.append(
            {
                "split": split_name,
                "rule": SPLIT_RULES[split_name],
                "row_count": len(subset),
                "percent_of_modelling_view": percent(len(subset), len(df)),
                "min_assessment_year": subset["assessment_year"].min(),
                "max_assessment_year": subset["assessment_year"].max(),
                "mean_berrating": subset["berrating"].mean(),
                "median_berrating": subset["berrating"].median(),
                "mean_co2rating": subset["co2rating"].mean(),
                "median_co2rating": subset["co2rating"].median(),
            }
        )
    split_counts = pd.DataFrame(rows)
    split_counts.to_csv(TABLES_DIR / "model_a_split_counts_v1.csv", index=False)
    return split_counts


def save_features_used() -> pd.DataFrame:
    """Save the feature list actually used by Model A v1."""
    rows = []
    for col in MAIN_FEATURES:
        rows.append(
            {
                "feature_name": col,
                "role": "main_predictor",
                "feature_type": "numeric" if col in NUMERIC_FEATURES else "categorical",
                "preprocessing": "median_impute_scale_for_linear; median_impute_for_hgb"
                if col in NUMERIC_FEATURES
                else "Missing_category_then_one_hot_for_linear; Missing_category_then_ordinal_for_hgb",
            }
        )
    features = pd.DataFrame(rows)
    features.to_csv(TABLES_DIR / "model_a_features_used_v1.csv", index=False)
    return features


def make_one_hot_encoder() -> Any:
    """Create OneHotEncoder with sklearn-version compatible arguments."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def linear_preprocessor() -> Any:
    """Preprocessor for LogisticRegression and Ridge models."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", make_one_hot_encoder()),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ]
    )


def hgb_preprocessor() -> Any:
    """Preprocessor for HistGradientBoosting models."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "ordinal",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ]
    )


def make_logistic() -> Any:
    """Create LogisticRegression with n_jobs if supported."""
    kwargs: dict[str, Any] = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "random_state": 42,
    }
    if "n_jobs" in inspect.signature(LogisticRegression).parameters:
        kwargs["n_jobs"] = -1
    return LogisticRegression(**kwargs)


def get_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities with a safe fallback."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1]
        return np.asarray(proba).ravel()
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-scores))
    return model.predict(x)


def safe_metric(metric_name: str, y_true: pd.Series, y_score_or_pred: np.ndarray) -> float:
    """Calculate metrics that may fail for one-class splits."""
    try:
        if metric_name == "roc_auc":
            return float(roc_auc_score(y_true, y_score_or_pred))
        if metric_name == "average_precision":
            return float(average_precision_score(y_true, y_score_or_pred))
    except Exception:
        return np.nan
    raise ValueError(f"Unknown metric: {metric_name}")


def classification_metrics(
    split_name: str,
    model_name: str,
    target_name: str,
    y_true: pd.Series,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Calculate classification metrics."""
    y_pred = (y_proba >= 0.5).astype(int)
    return {
        "split": split_name,
        "model_name": model_name,
        "target_name": target_name,
        "n_rows": len(y_true),
        "positive_rate": float(np.mean(y_true)),
        "roc_auc": safe_metric("roc_auc", y_true, y_proba),
        "average_precision": safe_metric("average_precision", y_true, y_proba),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def top_fraction_metrics(y_true: pd.Series, y_score: np.ndarray, fraction: float) -> dict[str, Any]:
    """Calculate top-risk screening metrics for one top fraction."""
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score)
    n_rows = len(y)
    selected_n = max(1, int(math.ceil(n_rows * fraction)))
    order = np.argsort(-scores, kind="mergesort")
    selected = order[:selected_n]
    positives_selected = int(y[selected].sum())
    total_positives = int(y.sum())
    base_rate = total_positives / n_rows if n_rows else np.nan
    precision_at_k = positives_selected / selected_n if selected_n else np.nan
    recall_at_k = positives_selected / total_positives if total_positives else np.nan
    lift_at_k = precision_at_k / base_rate if base_rate else np.nan
    suffix = "10" if np.isclose(fraction, 0.10) else "20"
    return {
        f"precision_at_top_{suffix}_percent": precision_at_k,
        f"recall_at_top_{suffix}_percent": recall_at_k,
        f"lift_at_top_{suffix}_percent": lift_at_k,
        f"captured_positives_top_{suffix}_percent": positives_selected,
    }


def screening_metrics(
    split_name: str,
    model_name: str,
    target_name: str,
    y_true: pd.Series,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Calculate top-10 and top-20 screening metrics."""
    metrics = {
        "split": split_name,
        "model_name": model_name,
        "target_name": target_name,
        "n_rows": len(y_true),
        "total_positives": int(np.asarray(y_true).sum()),
        "base_positive_rate": float(np.asarray(y_true).mean()),
    }
    metrics.update(top_fraction_metrics(y_true, y_score, 0.10))
    metrics.update(top_fraction_metrics(y_true, y_score, 0.20))
    return metrics


def regression_metrics(
    split_name: str,
    model_name: str,
    target_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, Any]:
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
    y_pred: np.ndarray,
    thresholds: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate continuous predictions as top-risk scores."""
    top10_target = "high_ber_top_10_percent" if continuous_target == "berrating" else "high_co2_top_10_percent"
    top20_target = "high_ber_top_20_percent" if continuous_target == "berrating" else "high_co2_top_20_percent"
    top10_threshold = float(thresholds.loc[thresholds["target_name"].eq(top10_target), "threshold_value"].iloc[0])
    top20_threshold = float(thresholds.loc[thresholds["target_name"].eq(top20_target), "threshold_value"].iloc[0])

    y_top10 = (y_actual_continuous >= top10_threshold).astype(int)
    y_top20 = (y_actual_continuous >= top20_threshold).astype(int)
    top10_metrics = top_fraction_metrics(y_top10, y_pred, 0.10)
    top20_metrics = top_fraction_metrics(y_top20, y_pred, 0.20)
    return {
        "split": split_name,
        "model_name": model_name,
        "continuous_target": continuous_target,
        "n_rows": len(y_actual_continuous),
        "training_threshold_top_10": top10_threshold,
        "training_threshold_top_20": top20_threshold,
        "actual_top_10_positive_count": int(y_top10.sum()),
        "actual_top_20_positive_count": int(y_top20.sum()),
        "base_top_10_positive_rate": float(y_top10.mean()),
        "base_top_20_positive_rate": float(y_top20.mean()),
        "precision_at_top_10_percent": top10_metrics["precision_at_top_10_percent"],
        "recall_at_top_10_percent": top10_metrics["recall_at_top_10_percent"],
        "lift_at_top_10_percent": top10_metrics["lift_at_top_10_percent"],
        "captured_positives_top_10_percent": top10_metrics["captured_positives_top_10_percent"],
        "precision_at_top_20_percent": top20_metrics["precision_at_top_20_percent"],
        "recall_at_top_20_percent": top20_metrics["recall_at_top_20_percent"],
        "lift_at_top_20_percent": top20_metrics["lift_at_top_20_percent"],
        "captured_positives_top_20_percent": top20_metrics["captured_positives_top_20_percent"],
    }


def init_prediction_frame(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    """Create a compact prediction output frame for test/holdout only."""
    subset = df.loc[df["split"] == split_name].copy()
    cols = ["split", "row_id_original", "berrating", "co2rating"] + BINARY_TARGETS
    return subset[cols].rename(
        columns={
            "berrating": "actual_berrating",
            "co2rating": "actual_co2rating",
        }
    )


def fit_and_evaluate_classifiers(
    df: pd.DataFrame,
    thresholds: pd.DataFrame,
    prediction_frames: dict[str, pd.DataFrame],
    errors: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit classifiers for all binary targets and evaluate all splits."""
    class_rows: list[dict[str, Any]] = []
    screening_rows: list[dict[str, Any]] = []
    x_train = df.loc[df["split"] == "train", MAIN_FEATURES]

    for target_name in BINARY_TARGETS:
        print(f"\nTraining classification models for {target_name}")
        y_train = df.loc[df["split"] == "train", target_name]
        model_specs = [
            ("dummy_prior", DummyClassifier(strategy="prior")),
            (
                "logistic",
                Pipeline(steps=[("preprocess", linear_preprocessor()), ("model", make_logistic())]),
            ),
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

        for model_key, model in model_specs:
            display = CLASSIFICATION_MODEL_DISPLAY[model_key]
            print(f"  Fitting {display}")
            try:
                model.fit(x_train, y_train)
                if model_key in {"logistic", "hgb"}:
                    model_path = MODELS_DIR / f"model_a_{model_key}_{TARGET_SHORT_NAMES[target_name]}_v1.joblib"
                    joblib.dump(model, model_path)

                for split_name in ["train", "validation", "test", "sensitivity_holdout"]:
                    split_mask = df["split"].eq(split_name)
                    x_split = df.loc[split_mask, MAIN_FEATURES]
                    y_split = df.loc[split_mask, target_name]
                    y_proba = get_probability(model, x_split)
                    class_rows.append(classification_metrics(split_name, display, target_name, y_split, y_proba))
                    screening_rows.append(screening_metrics(split_name, display, target_name, y_split, y_proba))

                    if split_name in prediction_frames:
                        col = f"pred_proba_{model_key}_{target_name}"
                        prediction_frames[split_name][col] = y_proba

            except Exception as exc:
                error_text = traceback.format_exc()
                print(f"  ERROR: {display} failed for {target_name}: {exc}")
                errors.append(
                    {
                        "stage": "classification",
                        "model_name": display,
                        "target_name": target_name,
                        "error": str(exc),
                        "traceback": error_text,
                    }
                )
            finally:
                gc.collect()

    return pd.DataFrame(class_rows), pd.DataFrame(screening_rows)


def fit_and_evaluate_regressors(
    df: pd.DataFrame,
    thresholds: pd.DataFrame,
    prediction_frames: dict[str, pd.DataFrame],
    errors: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit regressors for continuous targets and evaluate all splits."""
    regression_rows: list[dict[str, Any]] = []
    regression_screening_rows: list[dict[str, Any]] = []
    x_train = df.loc[df["split"] == "train", MAIN_FEATURES]

    for target_name in CONTINUOUS_TARGETS:
        print(f"\nTraining regression models for {target_name}")
        y_train = df.loc[df["split"] == "train", target_name]
        model_specs = [
            ("dummy_median", DummyRegressor(strategy="median")),
            (
                "ridge",
                Pipeline(steps=[("preprocess", linear_preprocessor()), ("model", Ridge(alpha=1.0))]),
            ),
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

        for model_key, model in model_specs:
            display = REGRESSION_MODEL_DISPLAY[model_key]
            print(f"  Fitting {display}")
            try:
                model.fit(x_train, y_train)
                if model_key in {"ridge", "hgb_reg"}:
                    model_path = MODELS_DIR / f"model_a_{model_key}_{REG_TARGET_SHORT_NAMES[target_name]}_v1.joblib"
                    joblib.dump(model, model_path)

                for split_name in ["train", "validation", "test", "sensitivity_holdout"]:
                    split_mask = df["split"].eq(split_name)
                    x_split = df.loc[split_mask, MAIN_FEATURES]
                    y_split = df.loc[split_mask, target_name]
                    y_pred = model.predict(x_split)
                    regression_rows.append(regression_metrics(split_name, display, target_name, y_split, y_pred))
                    regression_screening_rows.append(
                        regression_screening_metrics(split_name, display, target_name, y_split, y_pred, thresholds)
                    )
                    if split_name in prediction_frames:
                        col = f"pred_{model_key}_{target_name}"
                        prediction_frames[split_name][col] = y_pred

            except Exception as exc:
                error_text = traceback.format_exc()
                print(f"  ERROR: {display} failed for {target_name}: {exc}")
                errors.append(
                    {
                        "stage": "regression",
                        "model_name": display,
                        "target_name": target_name,
                        "error": str(exc),
                        "traceback": error_text,
                    }
                )
            finally:
                gc.collect()

    return pd.DataFrame(regression_rows), pd.DataFrame(regression_screening_rows)


def create_model_comparison_summary(
    classification_metrics_df: pd.DataFrame,
    screening_metrics_df: pd.DataFrame,
    regression_metrics_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create concise model comparison summary."""
    rows: list[dict[str, Any]] = []
    if not screening_metrics_df.empty:
        validation = screening_metrics_df.loc[screening_metrics_df["split"].eq("validation")]
        for target_name in BINARY_TARGETS:
            target_validation = validation.loc[validation["target_name"].eq(target_name)]
            if target_validation.empty:
                continue
            best = target_validation.sort_values(
                ["recall_at_top_20_percent", "lift_at_top_20_percent"],
                ascending=False,
            ).iloc[0]
            for split_name in ["validation", "test", "sensitivity_holdout"]:
                split_row = screening_metrics_df.loc[
                    screening_metrics_df["split"].eq(split_name)
                    & screening_metrics_df["target_name"].eq(target_name)
                    & screening_metrics_df["model_name"].eq(best["model_name"])
                ]
                class_row = classification_metrics_df.loc[
                    classification_metrics_df["split"].eq(split_name)
                    & classification_metrics_df["target_name"].eq(target_name)
                    & classification_metrics_df["model_name"].eq(best["model_name"])
                ]
                if split_row.empty:
                    continue
                split_row = split_row.iloc[0]
                class_auc = class_row["roc_auc"].iloc[0] if not class_row.empty else np.nan
                rows.append(
                    {
                        "summary_type": "best_validation_screening_model_by_binary_target",
                        "target_name": target_name,
                        "selected_model": best["model_name"],
                        "reported_split": split_name,
                        "roc_auc": class_auc,
                        "recall_at_top_20_percent": split_row["recall_at_top_20_percent"],
                        "lift_at_top_20_percent": split_row["lift_at_top_20_percent"],
                        "precision_at_top_20_percent": split_row["precision_at_top_20_percent"],
                        "recall_at_top_10_percent": split_row["recall_at_top_10_percent"],
                        "lift_at_top_10_percent": split_row["lift_at_top_10_percent"],
                    }
                )

    if not regression_metrics_df.empty:
        validation_reg = regression_metrics_df.loc[regression_metrics_df["split"].eq("validation")]
        for target_name in CONTINUOUS_TARGETS:
            target_validation = validation_reg.loc[validation_reg["target_name"].eq(target_name)]
            if target_validation.empty:
                continue
            best = target_validation.sort_values("r2", ascending=False).iloc[0]
            rows.append(
                {
                    "summary_type": "best_validation_regression_model_by_target",
                    "target_name": target_name,
                    "selected_model": best["model_name"],
                    "reported_split": "validation",
                    "roc_auc": np.nan,
                    "recall_at_top_20_percent": np.nan,
                    "lift_at_top_20_percent": np.nan,
                    "precision_at_top_20_percent": np.nan,
                    "recall_at_top_10_percent": np.nan,
                    "lift_at_top_10_percent": np.nan,
                    "r2": best["r2"],
                    "mae": best["mae"],
                    "rmse": best["rmse"],
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES_DIR / "model_a_model_comparison_summary_v1.csv", index=False)
    return summary


def save_predictions(prediction_frames: dict[str, pd.DataFrame]) -> None:
    """Save test and 2026 holdout predictions only."""
    prediction_frames["test"].to_parquet(MODEL_OUTPUTS_DIR / "model_a_test_predictions_v1.parquet", index=False)
    prediction_frames["sensitivity_holdout"].to_parquet(
        MODEL_OUTPUTS_DIR / "model_a_2026_holdout_predictions_v1.parquet",
        index=False,
    )


def save_metric_tables(
    classification_metrics_df: pd.DataFrame,
    screening_metrics_df: pd.DataFrame,
    regression_metrics_df: pd.DataFrame,
    regression_screening_df: pd.DataFrame,
) -> None:
    """Save all metric tables."""
    classification_metrics_df.to_csv(TABLES_DIR / "model_a_classification_metrics_v1.csv", index=False)
    screening_metrics_df.to_csv(TABLES_DIR / "model_a_screening_metrics_v1.csv", index=False)
    regression_metrics_df.to_csv(TABLES_DIR / "model_a_regression_metrics_v1.csv", index=False)
    regression_screening_df.to_csv(TABLES_DIR / "model_a_regression_screening_metrics_v1.csv", index=False)


def plot_metric_bar(df: pd.DataFrame, filename: str, split_name: str, metric: str, title: str) -> None:
    """Create a simple metric comparison bar chart."""
    if df.empty or metric not in df.columns:
        return
    subset = df.loc[df["split"].eq(split_name)].copy()
    if subset.empty:
        return
    subset["label"] = subset["target_name"].astype(str) + "\n" + subset["model_name"].astype(str)
    subset = subset.dropna(subset=[metric])
    if subset.empty:
        return
    plt.figure(figsize=(12, 6))
    plt.bar(subset["label"], subset[metric])
    plt.title(title)
    plt.ylabel(metric)
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def plot_regression_r2(regression_metrics_df: pd.DataFrame) -> None:
    """Create validation R2 comparison plot."""
    if regression_metrics_df.empty:
        return
    subset = regression_metrics_df.loc[regression_metrics_df["split"].eq("validation")].copy()
    subset = subset.dropna(subset=["r2"])
    if subset.empty:
        return
    subset["label"] = subset["target_name"].astype(str) + "\n" + subset["model_name"].astype(str)
    plt.figure(figsize=(9, 5))
    plt.bar(subset["label"], subset["r2"])
    plt.title("Model A validation R2 comparison")
    plt.ylabel("r2")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_a_regression_r2_comparison_v1.png", dpi=160)
    plt.close()


def create_figures(
    classification_metrics_df: pd.DataFrame,
    screening_metrics_df: pd.DataFrame,
    regression_metrics_df: pd.DataFrame,
) -> None:
    """Create requested model-comparison figures."""
    plot_metric_bar(
        screening_metrics_df,
        "model_a_validation_lift_comparison_v1.png",
        "validation",
        "lift_at_top_20_percent",
        "Model A validation lift at top 20 percent",
    )
    plot_metric_bar(
        screening_metrics_df,
        "model_a_test_lift_comparison_v1.png",
        "test",
        "lift_at_top_20_percent",
        "Model A test lift at top 20 percent",
    )
    plot_metric_bar(
        classification_metrics_df,
        "model_a_validation_roc_auc_comparison_v1.png",
        "validation",
        "roc_auc",
        "Model A validation ROC-AUC comparison",
    )
    plot_regression_r2(regression_metrics_df)


def format_threshold_lines(thresholds: pd.DataFrame) -> str:
    """Format threshold values for notes."""
    return "\n".join(
        f"- `{row['target_name']}`: {row['threshold_value']:.4f} "
        f"(training positive rate {row['train_positive_rate']:.4f})"
        for _, row in thresholds.iterrows()
    )


def format_split_lines(split_counts: pd.DataFrame) -> str:
    """Format split counts for notes."""
    return "\n".join(
        f"- {row['split']}: {int(row['row_count']):,} rows ({row['percent_of_modelling_view']:.2f}%)"
        for _, row in split_counts.iterrows()
    )


def best_validation_lines(summary: pd.DataFrame) -> str:
    """Format best-model summary for notes."""
    rows = summary.loc[summary["summary_type"].eq("best_validation_screening_model_by_binary_target")]
    validation = rows.loc[rows["reported_split"].eq("validation")]
    if validation.empty:
        return "- No successful validation screening models."
    return "\n".join(
        f"- `{row['target_name']}`: {row['selected_model']} "
        f"(recall@20={row['recall_at_top_20_percent']:.4f}, lift@20={row['lift_at_top_20_percent']:.4f})"
        for _, row in validation.iterrows()
    )


def split_performance_lines(summary: pd.DataFrame, split_name: str) -> str:
    """Format selected-model performance for a split."""
    rows = summary.loc[
        summary["summary_type"].eq("best_validation_screening_model_by_binary_target")
        & summary["reported_split"].eq(split_name)
    ]
    if rows.empty:
        return f"- No successful {split_name} screening models."
    return "\n".join(
        f"- `{row['target_name']}` using {row['selected_model']}: "
        f"recall@20={row['recall_at_top_20_percent']:.4f}, "
        f"lift@20={row['lift_at_top_20_percent']:.4f}, "
        f"ROC-AUC={row['roc_auc']:.4f}"
        for _, row in rows.iterrows()
    )


def write_notes(
    df: pd.DataFrame,
    split_counts: pd.DataFrame,
    thresholds: pd.DataFrame,
    comparison_summary: pd.DataFrame,
    errors: list[dict[str, Any]],
) -> None:
    """Write Model A screening notes."""
    error_lines = (
        "\n".join(f"- {err['stage']} | {err['model_name']} | {err['target_name']}: {err['error']}" for err in errors)
        if errors
        else "- None"
    )
    notes = f"""# Model A Screening V1 Notes

## 1. Dataset and modelling view

- Input dataset: `data/processed/ber_clean_existing_v2.parquet`
- Modelling rows after excluding `construction_age < 0`: {len(df):,}
- 2026 records are treated as sensitivity/holdout only.

Split counts:

{format_split_lines(split_counts)}

## 2. Feature set

Main Model A features:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

`ventilationmethod`, year variables, `floor_area_band`, and `purposeofrating` are sensitivity-only and are not used in Model A screening v1.

No high-leakage BER output variables, detailed U-values, system efficiencies, delivered-energy components, primary-energy components, CO2 components, EPC/CPC, or renewable output fields are used as predictors.

## 3. Target construction

Top-risk thresholds were learned from the training set only and applied unchanged to validation, test and 2026 holdout.

{format_threshold_lines(thresholds)}

## 4. Primary task

High-priority top-risk screening is the primary task. Continuous regression is secondary and supports interpretation/calibration only.

## 5. Main results

Best validation screening models by recall@20 and lift@20:

{best_validation_lines(comparison_summary)}

Test performance for those selected models:

{split_performance_lines(comparison_summary, "test")}

2026 holdout/sensitivity performance for those selected models:

{split_performance_lines(comparison_summary, "sensitivity_holdout")}

## 6. Interpretation caution

Model A screens for high modelled BER/DEAP energy and CO2 cases. It does not predict actual household energy use, does not claim actual retrofit savings, and does not include cost or equity.

## 7. Model errors or skipped models

{error_lines}

## 8. Next step

Review the results, select the final Model A model, and then run SHAP explainability on the selected Model A model.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_final_summary(
    df: pd.DataFrame,
    split_counts: pd.DataFrame,
    thresholds: pd.DataFrame,
    comparison_summary: pd.DataFrame,
) -> None:
    """Print requested terminal summary."""
    print("\nFinal Model A screening summary")
    print(f"Modelling rows after exclusions: {len(df):,}")
    print("\nSplit counts:")
    for _, row in split_counts.iterrows():
        print(f"- {row['split']}: {int(row['row_count']):,}")
    print("\nTraining thresholds:")
    for _, row in thresholds.iterrows():
        print(f"- {row['target_name']}: {row['threshold_value']:.4f}")
    print("\nBest validation model for each binary target by recall@20 and lift@20:")
    validation = comparison_summary.loc[
        comparison_summary["summary_type"].eq("best_validation_screening_model_by_binary_target")
        & comparison_summary["reported_split"].eq("validation")
    ]
    for _, row in validation.iterrows():
        print(
            f"- {row['target_name']}: {row['selected_model']} "
            f"recall@20={row['recall_at_top_20_percent']:.4f}, "
            f"lift@20={row['lift_at_top_20_percent']:.4f}"
        )
    print("\nTest performance for best models:")
    test_rows = comparison_summary.loc[
        comparison_summary["summary_type"].eq("best_validation_screening_model_by_binary_target")
        & comparison_summary["reported_split"].eq("test")
    ]
    for _, row in test_rows.iterrows():
        print(
            f"- {row['target_name']} using {row['selected_model']}: "
            f"recall@20={row['recall_at_top_20_percent']:.4f}, "
            f"lift@20={row['lift_at_top_20_percent']:.4f}, "
            f"ROC-AUC={row['roc_auc']:.4f}"
        )
    print("\nMain output tables:")
    for name in [
        "model_a_split_counts_v1.csv",
        "model_a_train_thresholds_v1.csv",
        "model_a_classification_metrics_v1.csv",
        "model_a_screening_metrics_v1.csv",
        "model_a_regression_metrics_v1.csv",
        "model_a_regression_screening_metrics_v1.csv",
        "model_a_model_comparison_summary_v1.csv",
    ]:
        print(f"- {TABLES_DIR / name}")
    print(f"Notes file: {NOTES_FILE}")


def main() -> None:
    """Run Model A screening v1."""
    ensure_dirs()
    if not check_dependencies():
        return
    require_inputs()
    validate_feature_whitelist()
    save_features_used()

    df = load_modelling_view()
    df = apply_missing_value_policy(df)
    df = assign_splits(df)
    df, thresholds = create_thresholds_and_targets(df)
    split_counts = create_split_counts(df)

    prediction_frames = {
        "test": init_prediction_frame(df, "test"),
        "sensitivity_holdout": init_prediction_frame(df, "sensitivity_holdout"),
    }
    errors: list[dict[str, Any]] = []

    classification_metrics_df, screening_metrics_df = fit_and_evaluate_classifiers(
        df, thresholds, prediction_frames, errors
    )
    regression_metrics_df, regression_screening_df = fit_and_evaluate_regressors(
        df, thresholds, prediction_frames, errors
    )
    save_metric_tables(
        classification_metrics_df,
        screening_metrics_df,
        regression_metrics_df,
        regression_screening_df,
    )
    save_predictions(prediction_frames)
    comparison_summary = create_model_comparison_summary(
        classification_metrics_df,
        screening_metrics_df,
        regression_metrics_df,
    )
    create_figures(classification_metrics_df, screening_metrics_df, regression_metrics_df)
    write_notes(df, split_counts, thresholds, comparison_summary, errors)
    print_final_summary(df, split_counts, thresholds, comparison_summary)


if __name__ == "__main__":
    main()
