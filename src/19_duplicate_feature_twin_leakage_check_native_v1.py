"""Check feature-twin leakage risk across native_v1 temporal splits.

The public BER dataset does not include a public address or MPRN, so exact
duplicate-dwelling identification is not possible. This script creates proxy
feature signatures and checks whether validation, test, and 2026 holdout records
share exact feature signatures with the training period.

This is a leakage sensitivity check only. It does not modify the cleaned
native_v1 dataset, retrain models, run SHAP, or create a priority score.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.metrics import average_precision_score, roc_auc_score

    SKLEARN_AVAILABLE = True
except ModuleNotFoundError:
    SKLEARN_AVAILABLE = False


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
THRESHOLDS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"
SCREENING_METRICS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_screening_metrics_native_v1.csv"
TEST_PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"
HOLDOUT_PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "model_outputs" / "model_a_2026_holdout_predictions_native_v1.parquet"
MODEL_A_NOTES_FILE = PROJECT_ROOT / "reports" / "notes" / "model_a_screening_native_v1_notes.md"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"
NOTES_FILE = NOTES_DIR / "duplicate_feature_twin_leakage_check_native_v1_notes.md"

SUMMARY_FILE = TABLES_DIR / "duplicate_feature_twin_summary_native_v1.csv"
TARGET_PROFILE_FILE = TABLES_DIR / "duplicate_feature_twin_target_profile_native_v1.csv"
PERFORMANCE_FILE = TABLES_DIR / "duplicate_feature_twin_model_performance_native_v1.csv"
EXAMPLES_FILE = TABLES_DIR / "duplicate_feature_twin_examples_native_v1.csv"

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
    "floor_area_band",
]

TARGETS = ["high_ber_top_20_percent", "high_co2_top_20_percent"]
TARGET_TO_CONTINUOUS = {
    "high_ber_top_20_percent": "berrating",
    "high_co2_top_20_percent": "co2rating",
}

SIGNATURE_SPECS = {
    "main_model_signature": [
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "groundfloorarea_sq_m_rounded",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
    ],
    "stricter_signature": [
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "year_of_construction",
        "groundfloorarea_sq_m_rounded",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
    ],
    "loose_signature": [
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "floor_area_band",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
    ],
}

SPLIT_ORDER = ["train", "validation", "test", "sensitivity_holdout"]
EVALUATION_SPLITS = ["validation", "test", "sensitivity_holdout"]


def ensure_dirs() -> None:
    """Create output folders if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def require_inputs() -> None:
    """Validate required inputs for the leakage proxy check."""
    required = [
        DATA_FILE,
        THRESHOLDS_FILE,
        SCREENING_METRICS_FILE,
        MODEL_A_NOTES_FILE,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))


def percent(numerator: float, denominator: float) -> float:
    """Return a rounded percent with zero-denominator protection."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Safely coerce a column to numeric."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def safe_text_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return text values with explicit missing labels."""
    if column not in df.columns:
        return pd.Series("Missing", index=df.index, dtype="object")
    return df[column].astype("object").where(df[column].notna(), "Missing").astype(str)


def load_modelling_view() -> pd.DataFrame:
    """Load native_v1 and reproduce the Model A modelling view."""
    columns = sorted(
        set(
            MAIN_FEATURES
            + [
                "year_of_construction",
                "floor_area_band",
                "berrating",
                "co2rating",
                "assessment_year",
                "construction_age",
            ]
        )
    )
    print(f"Loading native_v1 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE, columns=columns).copy()
    df["row_id_original"] = df.index

    for column in CATEGORICAL_FEATURES:
        if column in df.columns:
            df[column] = safe_text_series(df, column)
    for column in ["groundfloorarea_sq_m", "year_of_construction", "berrating", "co2rating", "assessment_year", "construction_age"]:
        df[column] = as_numeric(df, column)

    before = len(df)
    df = df.loc[~(df["construction_age"] < 0)].copy()
    print(f"Excluded construction_age < 0 rows: {before - len(df):,}")

    years = df["assessment_year"]
    df["split"] = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    excluded = int(df["split"].eq("excluded").sum())
    if excluded:
        print(f"Rows outside split rules ignored: {excluded:,}")
    df = df.loc[~df["split"].eq("excluded")].copy()

    print(f"Modelling rows: {len(df):,}")
    return df


def add_training_threshold_targets(df: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """Add top-20 targets using native Model A training thresholds."""
    df = df.copy()
    for target_name, continuous_target in TARGET_TO_CONTINUOUS.items():
        value = thresholds.loc[thresholds["target_name"].eq(target_name), "threshold_value"]
        if value.empty:
            raise ValueError(f"Missing training threshold for {target_name}")
        df[target_name] = (df[continuous_target] >= float(value.iloc[0])).astype(int)
    return df


def add_signature_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Create all three feature-twin signature keys."""
    df = df.copy()
    df["groundfloorarea_sq_m_rounded"] = as_numeric(df, "groundfloorarea_sq_m").round(0)
    df["groundfloorarea_sq_m_rounded"] = df["groundfloorarea_sq_m_rounded"].astype("Int64").astype("string").fillna("Missing")
    df["year_of_construction"] = as_numeric(df, "year_of_construction").round(0).astype("Int64").astype("string").fillna("Missing")

    for column in ["countyname", "dwellingtypedescr", "construction_period", "mainspaceheatingfuel", "mainwaterheatingfuel", "floor_area_band"]:
        df[column] = safe_text_series(df, column)

    for signature_name, columns in SIGNATURE_SPECS.items():
        key = df[columns[0]].astype("string").fillna("Missing")
        for column in columns[1:]:
            key = key.str.cat(df[column].astype("string").fillna("Missing"), sep=" | ")
        df[signature_name] = key.astype("object")
    return df


def dominant_value(series: pd.Series) -> str:
    """Return the most common value, or Missing if no values exist."""
    if series.empty:
        return "Missing"
    counts = series.astype("object").where(series.notna(), "Missing").astype(str).value_counts(dropna=False)
    return str(counts.index[0]) if not counts.empty else "Missing"


def create_twin_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, pd.Series]]:
    """Create row-level and unique-key feature-twin summary."""
    rows: list[dict[str, Any]] = []
    train_key_counts: dict[str, pd.Series] = {}
    train_key_sets: dict[str, pd.Series] = {}

    for signature_name in SIGNATURE_SPECS:
        train_keys = df.loc[df["split"].eq("train"), signature_name]
        key_counts = train_keys.value_counts(dropna=False)
        train_key_counts[signature_name] = key_counts
        train_key_sets[signature_name] = pd.Index(key_counts.index)
        train_unique_count = int(key_counts.size)

        for split_name in EVALUATION_SPLITS:
            split = df.loc[df["split"].eq(split_name)]
            split_keys = split[signature_name]
            row_has_twin = split_keys.isin(train_key_sets[signature_name])
            unique_keys = pd.Index(split_keys.drop_duplicates())
            unique_keys_in_train = unique_keys.isin(train_key_sets[signature_name])

            rows.append(
                {
                    "signature_type": signature_name,
                    "signature_columns": "; ".join(SIGNATURE_SPECS[signature_name]),
                    "train_unique_key_count": train_unique_count,
                    "split": split_name,
                    "row_count": len(split),
                    "rows_with_training_set_feature_twin": int(row_has_twin.sum()),
                    "percent_rows_with_training_set_feature_twin": percent(row_has_twin.sum(), len(split)),
                    "rows_without_training_set_feature_twin": int((~row_has_twin).sum()),
                    "percent_rows_without_training_set_feature_twin": percent((~row_has_twin).sum(), len(split)),
                    "split_unique_key_count": int(unique_keys.size),
                    "split_unique_keys_also_in_train": int(unique_keys_in_train.sum()),
                    "percent_unique_keys_also_in_train": percent(unique_keys_in_train.sum(), unique_keys.size),
                    "interpretation_note": "Proxy feature-twin check; not exact dwelling deduplication.",
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_FILE, index=False)
    return summary, train_key_counts, train_key_sets


def create_target_profile(df: pd.DataFrame, train_key_sets: dict[str, pd.Series]) -> pd.DataFrame:
    """Create target profiles by split and feature-twin status."""
    rows: list[dict[str, Any]] = []
    for signature_name in SIGNATURE_SPECS:
        for split_name in EVALUATION_SPLITS:
            split = df.loc[df["split"].eq(split_name)].copy()
            has_twin = split[signature_name].isin(train_key_sets[signature_name])
            cohorts = {
                "all_rows": split,
                "with_training_set_twin": split.loc[has_twin],
                "without_training_set_twin": split.loc[~has_twin],
            }
            for twin_status, cohort in cohorts.items():
                rows.append(
                    {
                        "signature_type": signature_name,
                        "split": split_name,
                        "twin_status": twin_status,
                        "row_count": len(cohort),
                        "percent_of_split": percent(len(cohort), len(split)),
                        "mean_berrating": as_numeric(cohort, "berrating").mean(),
                        "median_berrating": as_numeric(cohort, "berrating").median(),
                        "mean_co2rating": as_numeric(cohort, "co2rating").mean(),
                        "median_co2rating": as_numeric(cohort, "co2rating").median(),
                        "mean_groundfloorarea_sq_m": as_numeric(cohort, "groundfloorarea_sq_m").mean(),
                        "percent_high_ber_top_20_percent": percent(cohort["high_ber_top_20_percent"].sum(), len(cohort)),
                        "percent_high_co2_top_20_percent": percent(cohort["high_co2_top_20_percent"].sum(), len(cohort)),
                        "dominant_construction_period": dominant_value(cohort["construction_period"]) if len(cohort) else "Missing",
                        "dominant_dwelling_type": dominant_value(cohort["dwellingtypedescr"]) if len(cohort) else "Missing",
                        "dominant_mainspaceheatingfuel": dominant_value(cohort["mainspaceheatingfuel"]) if len(cohort) else "Missing",
                    }
                )

    profile = pd.DataFrame(rows)
    profile.to_csv(TARGET_PROFILE_FILE, index=False)
    return profile


def find_probability_column(predictions: pd.DataFrame, target_name: str) -> str | None:
    """Find the saved HGB probability column for a target."""
    exact = f"pred_proba_hgb_{target_name}"
    if exact in predictions.columns:
        return exact
    target_bits = target_name.replace("_percent", "").split("_")
    candidates = []
    for column in predictions.columns:
        text = column.lower()
        if "hgb" not in text:
            continue
        if "probability" not in text and "proba" not in text:
            continue
        if all(bit.lower() in text for bit in target_bits):
            candidates.append(column)
    return candidates[0] if candidates else None


def top_fraction_metrics(y_true: pd.Series, y_score: pd.Series, fraction: float) -> dict[str, Any]:
    """Calculate precision/recall at a fixed selected fraction."""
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
        }
    order = np.argsort(-scores, kind="mergesort")
    selected = order[:selected_count]
    positives_captured = int(y[selected].sum())
    total_positives = int(y.sum())
    return {
        f"selected_count_top_{suffix}_percent": selected_count,
        f"positives_captured_top_{suffix}_percent": positives_captured,
        f"precision_at_top_{suffix}_percent": positives_captured / selected_count if selected_count else np.nan,
        f"recall_at_top_{suffix}_percent": positives_captured / total_positives if total_positives else np.nan,
    }


def safe_average_precision(y_true: pd.Series, y_score: pd.Series) -> tuple[float, str]:
    """Calculate PR-AUC with notes when unavailable."""
    if not SKLEARN_AVAILABLE:
        return np.nan, "scikit-learn not available"
    y = np.asarray(y_true).astype(int)
    if len(y) == 0:
        return np.nan, "empty cohort"
    try:
        return float(average_precision_score(y, y_score)), ""
    except ValueError as exc:
        return np.nan, str(exc)


def safe_roc_auc(y_true: pd.Series, y_score: pd.Series) -> tuple[float, str]:
    """Calculate ROC-AUC only when both classes are present."""
    if not SKLEARN_AVAILABLE:
        return np.nan, "scikit-learn not available"
    y = np.asarray(y_true).astype(int)
    if len(y) == 0:
        return np.nan, "empty cohort"
    if len(np.unique(y)) < 2:
        return np.nan, "ROC-AUC unavailable because cohort has one class"
    try:
        return float(roc_auc_score(y, y_score)), ""
    except ValueError as exc:
        return np.nan, str(exc)


def performance_metrics(cohort_name: str, split_name: str, model_name: str, target_name: str, y_true: pd.Series, y_score: pd.Series) -> dict[str, Any]:
    """Calculate model-performance sensitivity metrics for a cohort."""
    y = np.asarray(y_true).astype(int)
    average_precision, ap_note = safe_average_precision(y_true, y_score)
    roc_auc, roc_note = safe_roc_auc(y_true, y_score)
    row: dict[str, Any] = {
        "split": split_name,
        "cohort": cohort_name,
        "model_name": model_name,
        "target_name": target_name,
        "n_rows": len(y),
        "realised_positive_count": int(y.sum()),
        "realised_positive_rate": float(y.mean()) if len(y) else np.nan,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "metric_note": "; ".join(note for note in [ap_note, roc_note] if note),
    }
    row.update(top_fraction_metrics(y_true, y_score, 0.10))
    row.update(top_fraction_metrics(y_true, y_score, 0.20))
    return row


def load_predictions_with_twin_flags(path: Path, split_name: str, train_main_keys: pd.Index) -> pd.DataFrame | None:
    """Load saved predictions and add primary signature-twin flag."""
    if not path.exists():
        return None
    predictions = pd.read_parquet(path).copy()
    predictions = add_signature_keys(predictions)
    predictions["split"] = split_name
    predictions["has_training_set_twin_main_model_signature"] = predictions["main_model_signature"].isin(train_main_keys)
    return predictions


def create_model_performance(train_key_sets: dict[str, pd.Series]) -> tuple[pd.DataFrame, str]:
    """Evaluate saved HGB top-20 predictions by primary twin status."""
    rows: list[dict[str, Any]] = []
    notes: list[str] = []

    prediction_specs = [
        ("test", "all_test_rows", TEST_PREDICTIONS_FILE),
        ("sensitivity_holdout", "all_2026_rows", HOLDOUT_PREDICTIONS_FILE),
    ]

    for split_name, all_label, path in prediction_specs:
        predictions = load_predictions_with_twin_flags(path, split_name, train_key_sets["main_model_signature"])
        if predictions is None:
            notes.append(f"Prediction file missing: {path}")
            continue

        cohorts = {
            all_label: predictions,
            f"{split_name}_with_training_set_twin": predictions.loc[predictions["has_training_set_twin_main_model_signature"]],
            f"{split_name}_without_training_set_twin": predictions.loc[~predictions["has_training_set_twin_main_model_signature"]],
        }

        for target_name in TARGETS:
            column = find_probability_column(predictions, target_name)
            if column is None:
                notes.append(f"No HGB probability column found for {target_name} in {path.name}")
                continue
            for cohort_name, cohort in cohorts.items():
                rows.append(
                    performance_metrics(
                        cohort_name=cohort_name,
                        split_name=split_name,
                        model_name="HistGradientBoostingClassifier",
                        target_name=target_name,
                        y_true=cohort[target_name],
                        y_score=cohort[column],
                    )
                )

    performance = pd.DataFrame(rows)
    if performance.empty:
        performance = pd.DataFrame(
            [
                {
                    "split": "",
                    "cohort": "",
                    "model_name": "",
                    "target_name": "",
                    "n_rows": 0,
                    "metric_note": "Model-performance sensitivity could not be calculated from saved predictions. "
                    + " ".join(notes),
                }
            ]
        )
    performance.to_csv(PERFORMANCE_FILE, index=False)
    return performance, " ".join(notes)


def create_examples(df: pd.DataFrame, train_key_counts: dict[str, pd.Series], train_key_sets: dict[str, pd.Series]) -> pd.DataFrame:
    """Create up to 100 test examples with training-set feature twins."""
    allocation = {
        "main_model_signature": 34,
        "stricter_signature": 33,
        "loose_signature": 33,
    }
    frames: list[pd.DataFrame] = []
    test = df.loc[df["split"].eq("test")].copy()
    feature_cols = [
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "year_of_construction",
        "groundfloorarea_sq_m",
        "floor_area_band",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
        "berrating",
        "co2rating",
        "assessment_year",
    ]
    for signature_name, n_rows in allocation.items():
        has_twin = test[signature_name].isin(train_key_sets[signature_name])
        examples = test.loc[has_twin].head(n_rows).copy()
        examples["signature_type"] = signature_name
        examples["key"] = examples[signature_name]
        examples["number_of_matching_train_records_for_key"] = examples[signature_name].map(train_key_counts[signature_name]).astype("Int64")
        examples["split"] = "test"
        frames.append(
            examples[
                ["split", "signature_type", "key"]
                + feature_cols
                + ["number_of_matching_train_records_for_key"]
            ]
        )
    examples_out = pd.concat(frames, ignore_index=True).head(100) if frames else pd.DataFrame()
    examples_out.to_csv(EXAMPLES_FILE, index=False)
    return examples_out


def get_summary_percent(summary: pd.DataFrame, signature_type: str, split_name: str) -> float:
    """Fetch percent rows with a training-set twin from the summary."""
    row = summary.loc[summary["signature_type"].eq(signature_type) & summary["split"].eq(split_name)]
    if row.empty:
        return np.nan
    return float(row["percent_rows_with_training_set_feature_twin"].iloc[0])


def material_difference(value_a: float, value_b: float, threshold: float = 5.0) -> str:
    """Describe whether an absolute difference appears material."""
    if pd.isna(value_a) or pd.isna(value_b):
        return "not available"
    diff = abs(float(value_a) - float(value_b))
    return "material" if diff >= threshold else "small"


def performance_difference_lines(performance: pd.DataFrame) -> list[str]:
    """Summarise all-test versus no-twin test performance differences."""
    if performance.empty or "target_name" not in performance.columns:
        return ["Model-performance sensitivity could not be calculated from saved predictions."]
    lines = []
    for target_name in TARGETS:
        all_row = performance.loc[performance["target_name"].eq(target_name) & performance["cohort"].eq("all_test_rows")]
        no_twin = performance.loc[
            performance["target_name"].eq(target_name) & performance["cohort"].eq("test_without_training_set_twin")
        ]
        if all_row.empty or no_twin.empty:
            continue
        all_row = all_row.iloc[0]
        no_twin = no_twin.iloc[0]
        recall_delta = float(no_twin["recall_at_top_20_percent"]) - float(all_row["recall_at_top_20_percent"])
        ap_delta = float(no_twin["average_precision"]) - float(all_row["average_precision"])
        lines.append(
            f"`{target_name}`: no-twin test minus all-test recall@20 = {recall_delta:.4f}; "
            f"PR-AUC difference = {ap_delta:.4f}"
        )
    return lines or ["No matching all-test and no-twin test rows were available."]


def profile_difference_lines(profile: pd.DataFrame) -> list[str]:
    """Summarise target profile differences for Signature A test rows."""
    lines = []
    for metric in ["mean_berrating", "mean_co2rating"]:
        with_row = profile.loc[
            profile["signature_type"].eq("main_model_signature")
            & profile["split"].eq("test")
            & profile["twin_status"].eq("with_training_set_twin")
        ]
        without_row = profile.loc[
            profile["signature_type"].eq("main_model_signature")
            & profile["split"].eq("test")
            & profile["twin_status"].eq("without_training_set_twin")
        ]
        if with_row.empty or without_row.empty:
            continue
        with_value = float(with_row[metric].iloc[0])
        without_value = float(without_row[metric].iloc[0])
        lines.append(
            f"`{metric}` differs by {without_value - with_value:.4f} "
            f"(without twin minus with twin; {material_difference(with_value, without_value, threshold=10 if metric == 'mean_berrating' else 2)} difference)."
        )
    return lines or ["Target-profile comparison was unavailable."]


def summary_lines(summary: pd.DataFrame) -> list[str]:
    """Format signature twin summary lines for notes."""
    lines = []
    for signature_name in SIGNATURE_SPECS:
        parts = []
        for split_name in EVALUATION_SPLITS:
            parts.append(f"{split_name} {get_summary_percent(summary, signature_name, split_name):.2f}%")
        lines.append(f"`{signature_name}`: " + "; ".join(parts))
    return lines


def write_notes(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    profile: pd.DataFrame,
    performance: pd.DataFrame,
    performance_note: str,
) -> None:
    """Write duplicate feature-twin leakage notes."""
    split_counts = df["split"].value_counts().to_dict()
    sig_a_test = get_summary_percent(summary, "main_model_signature", "test")
    sig_b_test = get_summary_percent(summary, "stricter_signature", "test")
    sig_c_test = get_summary_percent(summary, "loose_signature", "test")
    high_low_note = (
        "The main-signature test twin rate is high enough to report as a material sensitivity issue."
        if sig_a_test >= 50
        else "The main-signature test twin rate is not dominant, but remains important to document."
    )
    notes = f"""# Duplicate Feature-Twin Leakage Check Native V1 Notes

## 1. Purpose

This is a proxy check for possible repeated or near-identical dwelling records across temporal splits in the native_v1 BER dataset. It estimates how often validation, test and 2026 holdout records share identical feature signatures with the training period.

## 2. Why Perfect Deduplication Is Impossible

The public BER data does not include a public address or public MPRN, so exact duplicate-dwelling identification is not possible. This check cannot prove that the same physical dwelling appears across splits.

## 3. Signatures Tested

- Signature A, `main_model_signature`: county, dwelling type, construction period, rounded floor area, main space-heating fuel and main water-heating fuel.
- Signature B, `stricter_signature`: Signature A plus year of construction.
- Signature C, `loose_signature`: county, dwelling type, construction period, floor-area band, main space-heating fuel and main water-heating fuel.

## 4. Main Findings

Modelling rows: {len(df):,}. Split counts are train {split_counts.get('train', 0):,}, validation {split_counts.get('validation', 0):,}, test {split_counts.get('test', 0):,}, and 2026 holdout {split_counts.get('sensitivity_holdout', 0):,}.

Percent of rows with a training-set feature twin:

{format_bullets(summary_lines(summary))}

For test rows, Signature A is {sig_a_test:.2f}%, Signature B is {sig_b_test:.2f}%, and Signature C is {sig_c_test:.2f}%. {high_low_note} The stricter and looser signatures provide lower and upper proxy bounds around the main feature-set definition.

## 5. Target-Profile Comparison

For Signature A test rows:

{format_bullets(profile_difference_lines(profile))}

Rows with and without feature twins should be compared before interpreting model performance as fully independent temporal generalisation.

## 6. Model-Performance Sensitivity

Performance sensitivity based on saved HGB top-20 predictions:

{format_bullets(performance_difference_lines(performance))}

{performance_note if performance_note else 'Saved prediction files and HGB probability columns were available.'}

## 7. Interpretation

This does not prove whether the same physical dwelling appears across splits, but it provides a transparent sensitivity check for feature-level temporal leakage risk. A high feature-twin rate would mean Model A may partly benefit from recurring combinations of low-information characteristics, even when exact dwelling repeats cannot be identified.

## 8. Dissertation Wording

Because the public BER dataset does not contain a direct dwelling identifier such as an address or MPRN, repeated assessments of the same dwelling cannot be perfectly removed. To assess the risk that temporal performance was inflated by repeated or near-identical dwellings across train and test periods, a feature-twin sensitivity check was conducted. This check created proxy dwelling signatures from the restricted Model A feature set and measured whether validation/test records shared identical signatures with training records.

The results should be presented as a proxy leakage sensitivity analysis rather than a definitive deduplication exercise. Where performance remains similar for records without a training-set feature twin, this supports the robustness of the temporal screening results; where performance differs materially, the dissertation should report that limitation explicitly.

## 9. Next Step

Run the outlier-filter sensitivity check before creating the final technical priority score.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def format_bullets(items: list[str]) -> str:
    """Format markdown bullets."""
    if not items:
        return "- Not available"
    return "\n".join(f"- {item}" for item in items)


def print_summary(df: pd.DataFrame, summary: pd.DataFrame, performance: pd.DataFrame) -> None:
    """Print terminal summary."""
    split_counts = df["split"].value_counts().to_dict()
    print("\nDuplicate feature-twin leakage check native_v1 complete.")
    print(f"Modelling rows: {len(df):,}")
    print(
        "Split counts: "
        f"train={split_counts.get('train', 0):,}, "
        f"test={split_counts.get('test', 0):,}, "
        f"holdout={split_counts.get('sensitivity_holdout', 0):,}"
    )
    print(f"Signature A test rows with train twin: {get_summary_percent(summary, 'main_model_signature', 'test'):.4f}%")
    print(f"Signature B test rows with train twin: {get_summary_percent(summary, 'stricter_signature', 'test'):.4f}%")
    print(f"Signature C test rows with train twin: {get_summary_percent(summary, 'loose_signature', 'test'):.4f}%")
    print("\nPerformance difference all test vs no-twin test:")
    for line in performance_difference_lines(performance):
        print(f"- {line}")
    print(f"\nNotes path: {NOTES_FILE}")


def main() -> None:
    """Run the duplicate feature-twin leakage proxy check."""
    ensure_dirs()
    require_inputs()

    thresholds = pd.read_csv(THRESHOLDS_FILE)
    df = load_modelling_view()
    df = add_training_threshold_targets(df, thresholds)
    df = add_signature_keys(df)

    summary, train_key_counts, train_key_sets = create_twin_summary(df)
    profile = create_target_profile(df, train_key_sets)
    performance, performance_note = create_model_performance(train_key_sets)
    create_examples(df, train_key_counts, train_key_sets)
    write_notes(df, summary, profile, performance, performance_note)
    print_summary(df, summary, performance)


if __name__ == "__main__":
    main()
