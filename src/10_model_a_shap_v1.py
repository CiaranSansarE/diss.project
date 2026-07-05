"""Explain Model A HGB screening models with SHAP and robustness checks.

This script uses the saved Model A HistGradientBoostingClassifier pipelines.
It does not retrain Model A, does not build Model B, and does not modify the
cleaned v2 dataset. SHAP values are interpreted as explanations of the fitted
prediction function, not as causal retrofit effects.
"""

from __future__ import annotations

import math
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import joblib
    from sklearn.inspection import permutation_importance

    SKLEARN_AVAILABLE = True
except ModuleNotFoundError as exc:
    SKLEARN_AVAILABLE = False
    SKLEARN_IMPORT_ERROR = exc

try:
    import shap

    SHAP_AVAILABLE = True
except ModuleNotFoundError as exc:
    SHAP_AVAILABLE = False
    SHAP_IMPORT_ERROR = exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

THRESHOLDS_FILE = TABLES_DIR / "model_a_train_thresholds_v1.csv"
FEATURES_USED_FILE = TABLES_DIR / "model_a_features_used_v1.csv"
SCREENING_METRICS_FILE = TABLES_DIR / "model_a_screening_metrics_v1.csv"
SCREENING_NOTES_FILE = NOTES_DIR / "model_a_screening_v1_notes.md"
NOTES_FILE = NOTES_DIR / "model_a_shap_v1_notes.md"

GLOBAL_SHAP_FILE = TABLES_DIR / "model_a_shap_global_importance_v1.csv"
HOLDOUT_SHAP_FILE = TABLES_DIR / "model_a_shap_global_importance_2026_holdout_v1.csv"
COMPARISON_FILE = TABLES_DIR / "model_a_shap_ber_vs_co2_comparison_v1.csv"
PERMUTATION_FILE = TABLES_DIR / "model_a_permutation_importance_v1.csv"
FEATURE_RISK_FILE = TABLES_DIR / "model_a_feature_risk_summary_v1.csv"
TOP_RISK_PROFILE_FILE = TABLES_DIR / "model_a_top_risk_profile_v1.csv"
LOCAL_EXAMPLES_FILE = TABLES_DIR / "model_a_shap_local_examples_v1.csv"

RANDOM_STATE = 42
BACKGROUND_SAMPLE_SIZE = 1_000
TEST_SHAP_SAMPLE_SIZE = 5_000
HOLDOUT_SHAP_SAMPLE_SIZE = 3_000
PERMUTATION_SAMPLE_SIZE = 10_000
MIN_HEADLINE_CATEGORY_COUNT = 500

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

TOP_RISK_PROFILE_FEATURES = [
    "dwellingtypedescr",
    "construction_period",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "countyname",
]

CONTINUOUS_TARGETS = ["berrating", "co2rating"]

TARGET_TO_CONTINUOUS = {
    "high_ber_top_10_percent": "berrating",
    "high_ber_top_20_percent": "berrating",
    "high_co2_top_10_percent": "co2rating",
    "high_co2_top_20_percent": "co2rating",
}

MODEL_SPECS = [
    {
        "model_target": "high_ber_top_20_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_ber_top_20_v1.joblib",
        "short_name": "high_ber_top20",
        "is_main": True,
    },
    {
        "model_target": "high_co2_top_20_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_co2_top_20_v1.joblib",
        "short_name": "high_co2_top20",
        "is_main": True,
    },
    {
        "model_target": "high_ber_top_10_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_ber_top_10_v1.joblib",
        "short_name": "high_ber_top10",
        "is_main": False,
    },
    {
        "model_target": "high_co2_top_10_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_co2_top_10_v1.joblib",
        "short_name": "high_co2_top10",
        "is_main": False,
    },
]

FIGURE_NAMES = {
    "shap_high_ber_top20": FIGURES_DIR / "model_a_shap_bar_high_ber_top20_v1.png",
    "shap_high_co2_top20": FIGURES_DIR / "model_a_shap_bar_high_co2_top20_v1.png",
    "perm_high_ber_top20": FIGURES_DIR / "model_a_permutation_importance_high_ber_top20_v1.png",
    "perm_high_co2_top20": FIGURES_DIR / "model_a_permutation_importance_high_co2_top20_v1.png",
    "risk_period_ber": FIGURES_DIR / "model_a_feature_risk_construction_period_high_ber_top20_v1.png",
    "risk_period_co2": FIGURES_DIR / "model_a_feature_risk_construction_period_high_co2_top20_v1.png",
    "risk_fuel_co2": FIGURES_DIR / "model_a_feature_risk_mainspaceheatingfuel_high_co2_top20_v1.png",
    "risk_dwelling_ber": FIGURES_DIR / "model_a_feature_risk_dwellingtype_high_ber_top20_v1.png",
    "risk_floor_ber": FIGURES_DIR / "model_a_feature_risk_floorarea_high_ber_top20_v1.png",
    "risk_floor_co2": FIGURES_DIR / "model_a_feature_risk_floorarea_high_co2_top20_v1.png",
}


@dataclass
class ShapResult:
    """Container for SHAP values and metadata."""

    ok: bool
    model_target: str
    split_explained: str
    sample_size: int
    explainer_used: str
    feature_names: list[str]
    values: np.ndarray | None
    error: str | None = None


def ensure_dirs() -> None:
    """Create output folders."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def check_dependencies() -> None:
    """Report missing optional/required packages clearly."""
    if not SKLEARN_AVAILABLE:
        raise ModuleNotFoundError(
            "Required modelling packages are missing. Please run: pip install scikit-learn joblib"
        ) from SKLEARN_IMPORT_ERROR
    if not SHAP_AVAILABLE:
        print("pip install shap")
        print("SHAP is unavailable. The script will continue with permutation importance fallback outputs.")


def require_inputs() -> None:
    """Validate expected input files."""
    required = [
        DATA_FILE,
        THRESHOLDS_FILE,
        FEATURES_USED_FILE,
        SCREENING_METRICS_FILE,
        SCREENING_NOTES_FILE,
    ]
    required.extend(spec["model_path"] for spec in MODEL_SPECS if spec["is_main"])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def safe_percent(numerator: float, denominator: float) -> float:
    """Return a percentage with zero-denominator protection."""
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator) * 100.0


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Safely coerce a column to numeric."""
    return pd.to_numeric(df[column], errors="coerce")


def load_modelling_view() -> pd.DataFrame:
    """Load only required columns and reproduce the Model A modelling view."""
    print(f"Loading cleaned v2 dataset: {DATA_FILE}")
    needed_columns = sorted(set(MAIN_FEATURES + CONTINUOUS_TARGETS + ["assessment_year", "construction_age"]))
    df = pd.read_parquet(DATA_FILE, columns=needed_columns)
    df = df.copy()
    df["row_id_original"] = df.index

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object").where(df[col].notna(), "Missing")

    for col in ["groundfloorarea_sq_m", "berrating", "co2rating", "assessment_year", "construction_age"]:
        df[col] = as_numeric(df, col)

    before = len(df)
    df = df.loc[~(df["construction_age"] < 0)].copy()
    print(f"Excluded construction_age < 0 rows: {before - len(df):,}")

    years = df["assessment_year"]
    df["split"] = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    excluded = int((df["split"] == "excluded").sum())
    if excluded:
        print(f"Rows outside Model A split rules ignored: {excluded:,}")
    df = df.loc[df["split"] != "excluded"].copy()
    print(f"Modelling rows after exclusions: {len(df):,}")
    return df


def validate_feature_set() -> pd.DataFrame:
    """Confirm the Model A feature file matches the restricted six-feature set."""
    features = pd.read_csv(FEATURES_USED_FILE)
    used = features["feature_name"].astype(str).tolist()
    if used != MAIN_FEATURES:
        raise ValueError(f"Feature list mismatch. Expected {MAIN_FEATURES}; got {used}")
    return features


def add_target_labels(df: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """Recreate Model A binary labels from training thresholds."""
    df = df.copy()
    for target_name, continuous_target in TARGET_TO_CONTINUOUS.items():
        threshold = thresholds.loc[thresholds["target_name"].eq(target_name), "threshold_value"]
        if threshold.empty:
            raise ValueError(f"Missing training threshold for {target_name}")
        df[target_name] = (df[continuous_target] >= float(threshold.iloc[0])).astype(int)
    return df


def sample_split(df: pd.DataFrame, split_name: str, n: int) -> pd.DataFrame:
    """Sample a split reproducibly, using all rows if the split is smaller."""
    subset = df.loc[df["split"].eq(split_name)].copy()
    if len(subset) <= n:
        return subset
    return subset.sample(n=n, random_state=RANDOM_STATE)


def load_model(spec: dict[str, Any]) -> Any | None:
    """Load a saved fitted pipeline if present."""
    path = spec["model_path"]
    if not path.exists():
        print(f"Optional model not found, skipping: {path}")
        return None
    print(f"Loading model: {path}")
    return joblib.load(path)


def get_pipeline_parts(model: Any) -> tuple[Any, Any]:
    """Extract fitted preprocessing and estimator steps from a pipeline."""
    if not hasattr(model, "named_steps"):
        raise TypeError("Expected a fitted sklearn Pipeline with named_steps.")
    preprocess = model.named_steps.get("preprocess")
    estimator = model.named_steps.get("model")
    if preprocess is None or estimator is None:
        raise ValueError("Pipeline must contain 'preprocess' and 'model' steps.")
    return preprocess, estimator


def transform_features(model: Any, x_raw: pd.DataFrame) -> tuple[np.ndarray, list[str], Any]:
    """Apply the fitted preprocessor and return transformed feature names."""
    preprocess, estimator = get_pipeline_parts(model)
    transformed = preprocess.transform(x_raw)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed)

    try:
        raw_names = preprocess.get_feature_names_out()
        feature_names = [str(name).split("__", 1)[-1] for name in raw_names]
    except Exception:
        feature_names = MAIN_FEATURES.copy()

    if len(feature_names) != transformed.shape[1]:
        feature_names = [f"transformed_feature_{i}" for i in range(transformed.shape[1])]
    if transformed.shape[1] == len(MAIN_FEATURES):
        feature_names = MAIN_FEATURES.copy()
    return transformed, feature_names, estimator


def normalize_shap_values(raw_values: Any) -> np.ndarray:
    """Convert SHAP outputs to a 2D array for the positive class."""
    values = raw_values.values if hasattr(raw_values, "values") else raw_values
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    values = np.asarray(values)
    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        elif values.shape[0] == 2:
            values = values[1, :, :]
        else:
            values = values[:, :, 0]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP value shape: {values.shape}")
    return values


def compute_shap_values(
    model: Any,
    background_raw: pd.DataFrame,
    explain_raw: pd.DataFrame,
    model_target: str,
    split_explained: str,
) -> ShapResult:
    """Try SHAP explainers on transformed model inputs."""
    if not SHAP_AVAILABLE:
        return ShapResult(
            ok=False,
            model_target=model_target,
            split_explained=split_explained,
            sample_size=len(explain_raw),
            explainer_used="not_available",
            feature_names=MAIN_FEATURES.copy(),
            values=None,
            error="SHAP package is not installed. Run: pip install shap",
        )

    try:
        background_x, feature_names, estimator = transform_features(model, background_raw)
        explain_x, feature_names, _ = transform_features(model, explain_raw)

        try:
            explainer = shap.TreeExplainer(estimator, data=background_x, feature_names=feature_names)
            try:
                explanation = explainer(explain_x)
                explainer_used = "TreeExplainer"
            except Exception as additivity_exc:
                # sklearn HGB models can trip SHAP's additivity check even when
                # the transformed matrix shape is correct. Re-run without the
                # check and record that choice explicitly in the output tables.
                if "Additivity check failed" not in str(additivity_exc):
                    raise
                explanation = explainer(explain_x, check_additivity=False)
                explainer_used = "TreeExplainer_check_additivity_false"
            values = normalize_shap_values(explanation)
            return ShapResult(
                ok=True,
                model_target=model_target,
                split_explained=split_explained,
                sample_size=len(explain_raw),
                explainer_used=explainer_used,
                feature_names=feature_names,
                values=values,
            )
        except Exception as tree_exc:
            print(f"TreeExplainer failed for {model_target} on {split_explained}: {tree_exc}")

        def predict_positive(transformed_input: np.ndarray) -> np.ndarray:
            return estimator.predict_proba(transformed_input)[:, 1]

        explainer = shap.Explainer(
            predict_positive,
            background_x,
            feature_names=feature_names,
        )
        explanation = explainer(explain_x, max_evals=max(2 ** len(feature_names), (2 * len(feature_names)) + 1))
        values = normalize_shap_values(explanation)
        return ShapResult(
            ok=True,
            model_target=model_target,
            split_explained=split_explained,
            sample_size=len(explain_raw),
            explainer_used="Explainer",
            feature_names=feature_names,
            values=values,
        )
    except Exception as exc:
        return ShapResult(
            ok=False,
            model_target=model_target,
            split_explained=split_explained,
            sample_size=len(explain_raw),
            explainer_used="failed",
            feature_names=MAIN_FEATURES.copy(),
            values=None,
            error=f"{exc}\n{traceback.format_exc()}",
        )


def shap_importance_rows(result: ShapResult) -> list[dict[str, Any]]:
    """Create global mean absolute SHAP importance rows."""
    rows: list[dict[str, Any]] = []
    if result.ok and result.values is not None:
        mean_abs = np.abs(result.values).mean(axis=0)
        order = np.argsort(-mean_abs)
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "model_target": result.model_target,
                    "feature_name": result.feature_names[idx],
                    "mean_abs_shap": float(mean_abs[idx]),
                    "rank": rank,
                    "split_explained": result.split_explained,
                    "sample_size": result.sample_size,
                    "explainer_used": result.explainer_used,
                    "note": "SHAP values explain the fitted prediction function, not causal effects.",
                }
            )
        return rows

    for rank, feature in enumerate(result.feature_names, start=1):
        rows.append(
            {
                "model_target": result.model_target,
                "feature_name": feature,
                "mean_abs_shap": np.nan,
                "rank": rank,
                "split_explained": result.split_explained,
                "sample_size": result.sample_size,
                "explainer_used": result.explainer_used,
                "note": result.error or "SHAP failed; see permutation importance fallback.",
            }
        )
    return rows


def run_permutation_importance(
    model: Any,
    df_test: pd.DataFrame,
    model_target: str,
    short_name: str,
) -> pd.DataFrame:
    """Calculate permutation importance on a test sample as a robustness check."""
    sample = df_test.sample(n=min(PERMUTATION_SAMPLE_SIZE, len(df_test)), random_state=RANDOM_STATE)
    x_sample = sample[MAIN_FEATURES]
    y_sample = sample[model_target]
    print(f"Calculating permutation importance for {model_target} on {len(sample):,} test rows")
    try:
        result = permutation_importance(
            model,
            x_sample,
            y_sample,
            scoring="average_precision",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        order = np.argsort(-result.importances_mean)
        rows = []
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "model_target": model_target,
                    "model_short_name": short_name,
                    "feature_name": MAIN_FEATURES[idx],
                    "importance_mean": float(result.importances_mean[idx]),
                    "importance_std": float(result.importances_std[idx]),
                    "rank": rank,
                    "split_evaluated": "test_2025",
                    "sample_size": len(sample),
                    "scoring": "average_precision",
                    "note": "Permutation importance is a robustness check on the saved pipeline.",
                }
            )
        return pd.DataFrame(rows)
    except Exception as exc:
        rows = [
            {
                "model_target": model_target,
                "model_short_name": short_name,
                "feature_name": feature,
                "importance_mean": np.nan,
                "importance_std": np.nan,
                "rank": rank,
                "split_evaluated": "test_2025",
                "sample_size": len(sample),
                "scoring": "average_precision",
                "note": f"Permutation importance failed: {exc}",
            }
            for rank, feature in enumerate(MAIN_FEATURES, start=1)
        ]
        return pd.DataFrame(rows)


def add_floor_area_band(df: pd.DataFrame) -> pd.Series:
    """Create floor-area bins for risk summaries."""
    return pd.cut(
        df["groundfloorarea_sq_m"],
        bins=[-np.inf, 50, 80, 120, 180, 300, np.inf],
        labels=["under_50", "50_80", "80_120", "120_180", "180_300", "300_plus"],
    ).astype("object").where(df["groundfloorarea_sq_m"].notna(), "Missing")


def predict_probability(model: Any, x_raw: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities from a fitted pipeline."""
    probabilities = model.predict_proba(x_raw)
    if probabilities.ndim == 2 and probabilities.shape[1] > 1:
        return probabilities[:, 1]
    return np.asarray(probabilities).ravel()


def create_feature_risk_summary(
    model: Any,
    df_test: pd.DataFrame,
    model_target: str,
    short_name: str,
) -> pd.DataFrame:
    """Summarise predicted and observed risk by feature category/bin."""
    working = df_test.copy()
    working["predicted_probability"] = predict_probability(model, working[MAIN_FEATURES])
    working["groundfloorarea_sq_m_band"] = add_floor_area_band(working)

    rows: list[dict[str, Any]] = []
    summary_features = CATEGORICAL_FEATURES + ["groundfloorarea_sq_m_band"]
    for feature in summary_features:
        for category, group in working.groupby(feature, dropna=False, observed=False):
            category_count = len(group)
            included = category_count >= MIN_HEADLINE_CATEGORY_COUNT
            rows.append(
                {
                    "model_target": model_target,
                    "model_short_name": short_name,
                    "feature_name": "groundfloorarea_sq_m" if feature == "groundfloorarea_sq_m_band" else feature,
                    "category_or_bin": str(category),
                    "category_count": category_count,
                    "category_percent": safe_percent(category_count, len(working)),
                    "mean_predicted_probability": float(group["predicted_probability"].mean()),
                    "median_predicted_probability": float(group["predicted_probability"].median()),
                    "actual_positive_rate": float(group[model_target].mean()),
                    "mean_berrating": float(group["berrating"].mean()),
                    "median_berrating": float(group["berrating"].median()),
                    "mean_co2rating": float(group["co2rating"].mean()),
                    "median_co2rating": float(group["co2rating"].median()),
                    "headline_interpretation_included": included,
                    "note": "Headline category" if included else "Small category; interpret cautiously.",
                }
            )
    return pd.DataFrame(rows)


def create_top_risk_profile(
    model: Any,
    df_test: pd.DataFrame,
    model_target: str,
    short_name: str,
) -> pd.DataFrame:
    """Compare all test rows with the top predicted 20 percent."""
    working = df_test.copy()
    working["predicted_probability"] = predict_probability(model, working[MAIN_FEATURES])
    top_n = max(1, int(math.ceil(len(working) * 0.20)))
    top_rows = working.nlargest(top_n, "predicted_probability")

    cohorts = {
        "all_test_rows": working,
        "top_predicted_20_percent": top_rows,
    }

    rows: list[dict[str, Any]] = []
    for cohort_name, cohort in cohorts.items():
        rows.append(
            {
                "model_target": model_target,
                "model_short_name": short_name,
                "cohort": cohort_name,
                "profile_feature": "overall",
                "category": "all_rows",
                "row_count": len(cohort),
                "category_percent_within_cohort": 100.0,
                "mean_predicted_probability": float(cohort["predicted_probability"].mean()),
                "median_predicted_probability": float(cohort["predicted_probability"].median()),
                "actual_positive_rate": float(cohort[model_target].mean()),
                "mean_berrating": float(cohort["berrating"].mean()),
                "median_berrating": float(cohort["berrating"].median()),
                "mean_co2rating": float(cohort["co2rating"].mean()),
                "median_co2rating": float(cohort["co2rating"].median()),
                "note": "Overall cohort summary.",
            }
        )
        for feature in TOP_RISK_PROFILE_FEATURES:
            for category, group in cohort.groupby(feature, dropna=False, observed=False):
                rows.append(
                    {
                        "model_target": model_target,
                        "model_short_name": short_name,
                        "cohort": cohort_name,
                        "profile_feature": feature,
                        "category": str(category),
                        "row_count": len(group),
                        "category_percent_within_cohort": safe_percent(len(group), len(cohort)),
                        "mean_predicted_probability": float(group["predicted_probability"].mean()),
                        "median_predicted_probability": float(group["predicted_probability"].median()),
                        "actual_positive_rate": float(group[model_target].mean()),
                        "mean_berrating": float(group["berrating"].mean()),
                        "median_berrating": float(group["berrating"].median()),
                        "mean_co2rating": float(group["co2rating"].mean()),
                        "median_co2rating": float(group["co2rating"].median()),
                        "note": "Small category; interpret cautiously." if len(group) < MIN_HEADLINE_CATEGORY_COUNT else "Headline category.",
                    }
                )
    return pd.DataFrame(rows)


def top_positive_contributors(feature_names: list[str], values: np.ndarray, row_position: int) -> dict[str, Any]:
    """Return the top three positive SHAP contributors for one row."""
    row_values = values[row_position]
    positive_order = [idx for idx in np.argsort(-row_values) if row_values[idx] > 0]
    result: dict[str, Any] = {}
    for i in range(3):
        if i < len(positive_order):
            idx = positive_order[i]
            result[f"top_{i + 1}_positive_shap_feature"] = feature_names[idx]
            result[f"top_{i + 1}_positive_shap_value"] = float(row_values[idx])
        else:
            result[f"top_{i + 1}_positive_shap_feature"] = ""
            result[f"top_{i + 1}_positive_shap_value"] = np.nan
    return result


def create_local_examples(
    model: Any,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    model_target: str,
    short_name: str,
) -> pd.DataFrame:
    """Create local explanation examples for the 20 highest-risk test cases."""
    working = df_test.copy()
    working["predicted_probability"] = predict_probability(model, working[MAIN_FEATURES])
    top_cases = working.nlargest(20, "predicted_probability").copy()
    background = df_train.sample(n=min(BACKGROUND_SAMPLE_SIZE, len(df_train)), random_state=RANDOM_STATE)

    local_result = compute_shap_values(
        model,
        background[MAIN_FEATURES],
        top_cases[MAIN_FEATURES],
        model_target,
        "test_2025_local_top20",
    )

    rows: list[dict[str, Any]] = []
    for position, (_, row) in enumerate(top_cases.iterrows()):
        out = {
            "model_target": model_target,
            "model_short_name": short_name,
            "row_id_original": row["row_id_original"],
            "predicted_probability": float(row["predicted_probability"]),
            "actual_target_label": int(row[model_target]),
            "actual_berrating": float(row["berrating"]),
            "actual_co2rating": float(row["co2rating"]),
            "note": "Example only; not an individual retrofit recommendation.",
        }
        for feature in MAIN_FEATURES:
            out[feature] = row[feature]
        if local_result.ok and local_result.values is not None:
            out.update(top_positive_contributors(local_result.feature_names, local_result.values, position))
            out["shap_status"] = local_result.explainer_used
        else:
            out.update(
                {
                    "top_1_positive_shap_feature": "",
                    "top_1_positive_shap_value": np.nan,
                    "top_2_positive_shap_feature": "",
                    "top_2_positive_shap_value": np.nan,
                    "top_3_positive_shap_feature": "",
                    "top_3_positive_shap_value": np.nan,
                    "shap_status": local_result.error or "SHAP unavailable.",
                }
            )
        rows.append(out)
    return pd.DataFrame(rows)


def make_shap_comparison(global_shap_df: pd.DataFrame) -> pd.DataFrame:
    """Compare BER and CO2 top-20 global SHAP rankings."""
    ber = global_shap_df.loc[
        global_shap_df["model_target"].eq("high_ber_top_20_percent")
        & global_shap_df["split_explained"].eq("test_2025")
    ][["feature_name", "mean_abs_shap", "rank"]].rename(
        columns={"mean_abs_shap": "ber_top20_mean_abs_shap", "rank": "ber_rank"}
    )
    co2 = global_shap_df.loc[
        global_shap_df["model_target"].eq("high_co2_top_20_percent")
        & global_shap_df["split_explained"].eq("test_2025")
    ][["feature_name", "mean_abs_shap", "rank"]].rename(
        columns={"mean_abs_shap": "co2_top20_mean_abs_shap", "rank": "co2_rank"}
    )
    comparison = pd.merge(ber, co2, on="feature_name", how="outer")
    if comparison.empty:
        comparison = pd.DataFrame({"feature_name": MAIN_FEATURES})
    comparison["interpretation_note"] = comparison.apply(comparison_note, axis=1)
    comparison = comparison.sort_values(["ber_rank", "co2_rank"], na_position="last")
    return comparison


def comparison_note(row: pd.Series) -> str:
    """Create a short BER-vs-CO2 comparison note."""
    ber_rank = row.get("ber_rank")
    co2_rank = row.get("co2_rank")
    if pd.isna(ber_rank) or pd.isna(co2_rank):
        return "SHAP unavailable for at least one model; use permutation importance as fallback."
    diff = int(co2_rank) - int(ber_rank)
    if diff == 0:
        return "Same rank in BER and CO2 top-20 models."
    if diff > 0:
        return "Relatively more important in the BER top-20 model."
    return "Relatively more important in the CO2 top-20 model."


def plot_bar(
    df: pd.DataFrame,
    value_col: str,
    label_col: str,
    title: str,
    path: Path,
    max_rows: int = 10,
) -> None:
    """Create a readable horizontal bar chart."""
    if df.empty or value_col not in df.columns:
        create_placeholder_figure(path, f"No data available for {title}")
        return
    plot_df = df.dropna(subset=[value_col]).copy()
    if plot_df.empty:
        create_placeholder_figure(path, f"No numeric values available for {title}")
        return
    plot_df = plot_df.sort_values(value_col, ascending=False).head(max_rows)
    plot_df = plot_df.sort_values(value_col, ascending=True)
    plt.figure(figsize=(9, 5))
    plt.barh(plot_df[label_col].astype(str), plot_df[value_col])
    plt.title(title)
    plt.xlabel(value_col)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def create_placeholder_figure(path: Path, message: str) -> None:
    """Save a placeholder figure when an analysis step has no plottable data."""
    plt.figure(figsize=(8, 4))
    plt.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_feature_risk(
    feature_risk_df: pd.DataFrame,
    model_target: str,
    feature_name: str,
    path: Path,
    title: str,
) -> None:
    """Plot predicted risk by category/bin for a feature."""
    subset = feature_risk_df.loc[
        feature_risk_df["model_target"].eq(model_target)
        & feature_risk_df["feature_name"].eq(feature_name)
        & feature_risk_df["headline_interpretation_included"].eq(True)
    ].copy()
    if subset.empty:
        create_placeholder_figure(path, f"No headline categories available for {title}")
        return
    subset = subset.sort_values("mean_predicted_probability", ascending=False).head(12)
    subset = subset.sort_values("mean_predicted_probability", ascending=True)
    plt.figure(figsize=(10, 5))
    plt.barh(subset["category_or_bin"].astype(str), subset["mean_predicted_probability"])
    plt.title(title)
    plt.xlabel("Mean predicted probability")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def create_figures(
    global_shap_df: pd.DataFrame,
    permutation_df: pd.DataFrame,
    feature_risk_df: pd.DataFrame,
) -> None:
    """Create requested figures."""
    plot_bar(
        global_shap_df.loc[
            global_shap_df["model_target"].eq("high_ber_top_20_percent")
            & global_shap_df["split_explained"].eq("test_2025")
        ],
        "mean_abs_shap",
        "feature_name",
        "SHAP global importance: high BER top 20 percent",
        FIGURE_NAMES["shap_high_ber_top20"],
    )
    plot_bar(
        global_shap_df.loc[
            global_shap_df["model_target"].eq("high_co2_top_20_percent")
            & global_shap_df["split_explained"].eq("test_2025")
        ],
        "mean_abs_shap",
        "feature_name",
        "SHAP global importance: high CO2 top 20 percent",
        FIGURE_NAMES["shap_high_co2_top20"],
    )
    plot_bar(
        permutation_df.loc[permutation_df["model_target"].eq("high_ber_top_20_percent")],
        "importance_mean",
        "feature_name",
        "Permutation importance: high BER top 20 percent",
        FIGURE_NAMES["perm_high_ber_top20"],
    )
    plot_bar(
        permutation_df.loc[permutation_df["model_target"].eq("high_co2_top_20_percent")],
        "importance_mean",
        "feature_name",
        "Permutation importance: high CO2 top 20 percent",
        FIGURE_NAMES["perm_high_co2_top20"],
    )

    plot_feature_risk(
        feature_risk_df,
        "high_ber_top_20_percent",
        "construction_period",
        FIGURE_NAMES["risk_period_ber"],
        "Feature risk: construction period, high BER top 20 percent",
    )
    plot_feature_risk(
        feature_risk_df,
        "high_co2_top_20_percent",
        "construction_period",
        FIGURE_NAMES["risk_period_co2"],
        "Feature risk: construction period, high CO2 top 20 percent",
    )
    plot_feature_risk(
        feature_risk_df,
        "high_co2_top_20_percent",
        "mainspaceheatingfuel",
        FIGURE_NAMES["risk_fuel_co2"],
        "Feature risk: main space heating fuel, high CO2 top 20 percent",
    )
    plot_feature_risk(
        feature_risk_df,
        "high_ber_top_20_percent",
        "dwellingtypedescr",
        FIGURE_NAMES["risk_dwelling_ber"],
        "Feature risk: dwelling type, high BER top 20 percent",
    )
    plot_feature_risk(
        feature_risk_df,
        "high_ber_top_20_percent",
        "groundfloorarea_sq_m",
        FIGURE_NAMES["risk_floor_ber"],
        "Feature risk: floor area, high BER top 20 percent",
    )
    plot_feature_risk(
        feature_risk_df,
        "high_co2_top_20_percent",
        "groundfloorarea_sq_m",
        FIGURE_NAMES["risk_floor_co2"],
        "Feature risk: floor area, high CO2 top 20 percent",
    )


def top_features_text(global_shap_df: pd.DataFrame, model_target: str, n: int = 5) -> str:
    """Format top SHAP features for notes or terminal output."""
    subset = global_shap_df.loc[
        global_shap_df["model_target"].eq(model_target)
        & global_shap_df["split_explained"].eq("test_2025")
    ].sort_values("rank")
    if subset.empty or subset["mean_abs_shap"].isna().all():
        return "- SHAP unavailable; see permutation importance fallback."
    return "\n".join(
        f"- `{row['feature_name']}`: mean |SHAP| {row['mean_abs_shap']:.6f} (rank {int(row['rank'])})"
        for _, row in subset.head(n).iterrows()
    )


def top_risk_profile_text(profile_df: pd.DataFrame, model_target: str) -> str:
    """Summarise the top-risk profile at a high level."""
    subset = profile_df.loc[
        profile_df["model_target"].eq(model_target)
        & profile_df["cohort"].eq("top_predicted_20_percent")
        & profile_df["profile_feature"].eq("overall")
    ]
    if subset.empty:
        return "No top-risk profile was created."
    row = subset.iloc[0]
    return (
        f"The top predicted 20 percent for `{model_target}` contains {int(row['row_count']):,} test rows, "
        f"with mean BER {row['mean_berrating']:.2f}, median BER {row['median_berrating']:.2f}, "
        f"mean CO2 {row['mean_co2rating']:.2f}, and median CO2 {row['median_co2rating']:.2f}."
    )


def feature_risk_text(feature_risk_df: pd.DataFrame, model_target: str, feature_name: str) -> str:
    """Summarise the highest-risk headline category for one feature."""
    subset = feature_risk_df.loc[
        feature_risk_df["model_target"].eq(model_target)
        & feature_risk_df["feature_name"].eq(feature_name)
        & feature_risk_df["headline_interpretation_included"].eq(True)
    ].copy()
    if subset.empty:
        return f"- `{feature_name}`: no headline category met the count threshold."
    row = subset.sort_values("mean_predicted_probability", ascending=False).iloc[0]
    return (
        f"- `{feature_name}`: highest headline mean predicted probability is "
        f"`{row['category_or_bin']}` ({row['mean_predicted_probability']:.4f})."
    )


def shap_failures_text(results: list[ShapResult]) -> str:
    """Format SHAP failures for notes."""
    failures = [result for result in results if not result.ok]
    if not failures:
        return "- None"
    return "\n".join(
        f"- `{result.model_target}` on `{result.split_explained}`: {result.explainer_used}. "
        f"{str(result.error).splitlines()[0]}"
        for result in failures
    )


def write_notes(
    df: pd.DataFrame,
    explained_models: list[str],
    shap_results: list[ShapResult],
    global_shap_df: pd.DataFrame,
    feature_risk_df: pd.DataFrame,
    profile_df: pd.DataFrame,
) -> None:
    """Write the SHAP notes file."""
    train_n = int(df["split"].eq("train").sum())
    test_n = int(df["split"].eq("test").sum())
    holdout_n = int(df["split"].eq("sensitivity_holdout").sum())
    top10_explained = [target for target in explained_models if "top_10" in target]
    top10_text = (
        "Top-10 sensitivity models were also attempted: " + ", ".join(f"`{target}`" for target in top10_explained)
        if top10_explained
        else "Top-10 sensitivity models were not explained."
    )

    notes = f"""# Model A SHAP V1 Notes

## 1. Purpose

SHAP is used to interpret the selected Model A HistGradientBoostingClassifier screening models. The aim is to explain how the restricted low-information Model A prediction function ranks dwellings as high modelled BER/DEAP energy or CO2 cases.

## 2. Models explained

Main models:

- `high_ber_top_20_percent`
- `high_co2_top_20_percent`

{top10_text}

## 3. Data and sample

- Cleaned dataset: `data/processed/ber_clean_existing_v2.parquet`
- Modelling view after excluding `construction_age < 0`: {len(df):,} rows
- Training rows available for background sampling: {train_n:,}
- Main split explained: 2025 test set ({test_n:,} rows)
- SHAP background sample target: {BACKGROUND_SAMPLE_SIZE:,} rows
- SHAP 2025 test explanation sample target: {TEST_SHAP_SAMPLE_SIZE:,} rows
- 2026 holdout/sensitivity rows: {holdout_n:,}
- 2026 holdout SHAP sample target: {HOLDOUT_SHAP_SAMPLE_SIZE:,} rows

## 4. Feature set

The six Model A features are:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

No high-leakage BER output variables, detailed technical features, cost variables, equity variables, or post-outcome fields are used as predictors.

## 5. SHAP method

Saved fitted Model A pipelines were loaded from `outputs/models/`. The fitted preprocessing step was applied to the sampled raw Model A features so that SHAP explained the same transformed inputs used by the HistGradientBoostingClassifier estimator. TreeExplainer was attempted first; if it was not compatible, a general SHAP explainer was attempted. Permutation importance was also calculated on a 10,000-row 2025 test sample for the two main top-20 models as a robustness check.

Categorical SHAP direction should be interpreted cautiously because categorical variables are ordinal encoded before the HGB estimator. The global importance rankings are more suitable for the dissertation narrative than claims about exact category-level marginal effects.

## 6. Main global importance findings

Top SHAP features for `high_ber_top_20_percent`:

{top_features_text(global_shap_df, "high_ber_top_20_percent")}

Top SHAP features for `high_co2_top_20_percent`:

{top_features_text(global_shap_df, "high_co2_top_20_percent")}

The comparison table `outputs/tables/model_a_shap_ber_vs_co2_comparison_v1.csv` records similarities and differences between the BER and CO2 top-20 rankings.

## 7. Feature-risk patterns

Headline feature-risk patterns from the 2025 test split:

{feature_risk_text(feature_risk_df, "high_ber_top_20_percent", "construction_period")}
{feature_risk_text(feature_risk_df, "high_co2_top_20_percent", "construction_period")}
{feature_risk_text(feature_risk_df, "high_co2_top_20_percent", "mainspaceheatingfuel")}
{feature_risk_text(feature_risk_df, "high_ber_top_20_percent", "dwellingtypedescr")}
{feature_risk_text(feature_risk_df, "high_ber_top_20_percent", "groundfloorarea_sq_m")}
{feature_risk_text(feature_risk_df, "high_co2_top_20_percent", "groundfloorarea_sq_m")}

These patterns describe associations in modelled BER/DEAP outcomes and fitted model predictions. They are not causal retrofit effects.

## 8. Top-risk profiles

{top_risk_profile_text(profile_df, "high_ber_top_20_percent")}

{top_risk_profile_text(profile_df, "high_co2_top_20_percent")}

The detailed distribution table is saved to `outputs/tables/model_a_top_risk_profile_v1.csv`.

## 9. Interpretation caution

SHAP explains the fitted Model A prediction function. SHAP values are not causal effects. BER and CO2 are modelled asset-performance outputs, not measured household energy use. The model does not predict actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

SHAP failures or fallbacks:

{shap_failures_text(shap_results)}

## 10. Dissertation wording

The SHAP results indicate which low-information dwelling characteristics contributed most to the restricted screening model's prioritisation of high modelled energy and CO2 cases. Rather than showing causal retrofit effects, these results explain how the fitted screening model uses observable BER features to rank dwellings. This supports the dissertation's decision-support aim: to test whether a small set of transparent features can identify high-priority technical cases before detailed retrofit appraisal.

For the BER-based technical prioritisation framework, the explainability results provide a transparent bridge between model performance and substantive interpretation. If construction period, dwelling type, floor area and heating-fuel variables dominate the fitted rankings, the dissertation can argue that Model A is drawing on intelligible housing characteristics rather than opaque high-leakage BER outputs.

The CO2 and BER screening models should be discussed together but not treated as identical. Differences in feature importance can be used to explain why high modelled energy demand and high modelled emissions are related but distinct technical prioritisation targets.

## 11. Next step

- Review SHAP and permutation outputs.
- Decide the final Model A narrative.
- Create the BER-based technical priority score.
- Optionally run a lightweight Model B benchmark later.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_summary(
    explained_models: list[str],
    df: pd.DataFrame,
    global_shap_df: pd.DataFrame,
    holdout_completed: bool,
) -> None:
    """Print the requested terminal summary."""
    print("\nFinal Model A SHAP V1 summary")
    print("Models explained:")
    for target in explained_models:
        print(f"- {target}")
    print("\nSample sizes:")
    print(f"- background training sample target: {BACKGROUND_SAMPLE_SIZE:,}")
    print(f"- 2025 test SHAP sample target: {TEST_SHAP_SAMPLE_SIZE:,}")
    print(f"- 2026 holdout SHAP sample target: {HOLDOUT_SHAP_SAMPLE_SIZE:,}")
    print(f"- full 2025 test rows available: {int(df['split'].eq('test').sum()):,}")
    print(f"- full 2026 holdout rows available: {int(df['split'].eq('sensitivity_holdout').sum()):,}")
    print("\nTop 5 SHAP features for high_ber_top_20_percent:")
    print(top_features_text(global_shap_df, "high_ber_top_20_percent"))
    print("\nTop 5 SHAP features for high_co2_top_20_percent:")
    print(top_features_text(global_shap_df, "high_co2_top_20_percent"))
    print(f"\n2026 holdout SHAP completed: {holdout_completed}")
    print("\nMain output tables:")
    for path in [
        GLOBAL_SHAP_FILE,
        HOLDOUT_SHAP_FILE,
        COMPARISON_FILE,
        PERMUTATION_FILE,
        FEATURE_RISK_FILE,
        TOP_RISK_PROFILE_FILE,
        LOCAL_EXAMPLES_FILE,
    ]:
        print(f"- {path}")
    print(f"Notes file: {NOTES_FILE}")


def main() -> None:
    """Run Model A SHAP explainability workflow."""
    ensure_dirs()
    check_dependencies()
    require_inputs()
    validate_feature_set()

    thresholds = pd.read_csv(THRESHOLDS_FILE)
    df = load_modelling_view()
    df = add_target_labels(df, thresholds)

    df_train = df.loc[df["split"].eq("train")].copy()
    df_test = df.loc[df["split"].eq("test")].copy()
    df_holdout = df.loc[df["split"].eq("sensitivity_holdout")].copy()

    background = sample_split(df, "train", BACKGROUND_SAMPLE_SIZE)
    test_sample = sample_split(df, "test", TEST_SHAP_SAMPLE_SIZE)
    holdout_sample = sample_split(df, "sensitivity_holdout", HOLDOUT_SHAP_SAMPLE_SIZE)

    shap_results: list[ShapResult] = []
    global_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    permutation_frames: list[pd.DataFrame] = []
    feature_risk_frames: list[pd.DataFrame] = []
    profile_frames: list[pd.DataFrame] = []
    local_frames: list[pd.DataFrame] = []
    explained_models: list[str] = []

    for spec in MODEL_SPECS:
        model = load_model(spec)
        if model is None:
            continue

        model_target = spec["model_target"]
        short_name = spec["short_name"]
        explained_models.append(model_target)

        print(f"\nExplaining {model_target} with SHAP on 2025 test sample")
        test_result = compute_shap_values(
            model,
            background[MAIN_FEATURES],
            test_sample[MAIN_FEATURES],
            model_target,
            "test_2025",
        )
        shap_results.append(test_result)
        global_rows.extend(shap_importance_rows(test_result))

        print(f"Explaining {model_target} with SHAP on 2026 holdout sample")
        holdout_result = compute_shap_values(
            model,
            background[MAIN_FEATURES],
            holdout_sample[MAIN_FEATURES],
            model_target,
            "sensitivity_holdout_2026",
        )
        shap_results.append(holdout_result)
        holdout_rows.extend(shap_importance_rows(holdout_result))

        if spec["is_main"]:
            permutation_frames.append(run_permutation_importance(model, df_test, model_target, short_name))
            feature_risk_frames.append(create_feature_risk_summary(model, df_test, model_target, short_name))
            profile_frames.append(create_top_risk_profile(model, df_test, model_target, short_name))
            local_frames.append(create_local_examples(model, df_train, df_test, model_target, short_name))

    global_shap_df = pd.DataFrame(global_rows)
    holdout_shap_df = pd.DataFrame(holdout_rows)
    permutation_df = pd.concat(permutation_frames, ignore_index=True) if permutation_frames else pd.DataFrame()
    feature_risk_df = pd.concat(feature_risk_frames, ignore_index=True) if feature_risk_frames else pd.DataFrame()
    profile_df = pd.concat(profile_frames, ignore_index=True) if profile_frames else pd.DataFrame()
    local_df = pd.concat(local_frames, ignore_index=True) if local_frames else pd.DataFrame()
    comparison_df = make_shap_comparison(global_shap_df)

    global_shap_df.to_csv(GLOBAL_SHAP_FILE, index=False)
    holdout_shap_df.to_csv(HOLDOUT_SHAP_FILE, index=False)
    comparison_df.to_csv(COMPARISON_FILE, index=False)
    permutation_df.to_csv(PERMUTATION_FILE, index=False)
    feature_risk_df.to_csv(FEATURE_RISK_FILE, index=False)
    profile_df.to_csv(TOP_RISK_PROFILE_FILE, index=False)
    local_df.to_csv(LOCAL_EXAMPLES_FILE, index=False)

    create_figures(global_shap_df, permutation_df, feature_risk_df)
    write_notes(df, explained_models, shap_results, global_shap_df, feature_risk_df, profile_df)
    holdout_completed = any(
        result.ok and result.split_explained == "sensitivity_holdout_2026" for result in shap_results
    )
    print_summary(explained_models, df, global_shap_df, holdout_completed)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Model A SHAP V1 failed: {exc}", file=sys.stderr)
        raise
