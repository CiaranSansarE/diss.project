"""Outlier-filter sensitivity check for the native_v1 BER pipeline.

Tests whether the screening results depend on the target outlier caps used in
cleaning (BerRating > 1500 and CO2Rating > 500 removed). Three variants are
compared, changing ONLY the target caps:

- tight:   BerRating cap 1000, CO2Rating cap 300
- current: 1500 / 500 (baseline; existing cleaned file and model reused)
- loose:   no upper caps (non-positive BER and negative CO2 still removed)

Cleaning preprocessing is imported from script 14 and the modelling/threshold/
metric logic from script 17 via importlib, so no rule is re-derived with subtle
differences. The current variant is validated against the existing cleaned
file, cleaning log, persisted thresholds, and split sizes before anything else
runs. The existing cleaned dataset, models, and outputs are never modified.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

NATIVE_CANONICAL_FILE = PROJECT_ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
CLEAN_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
CLEANING_LOG_FILE = PROJECT_ROOT / "outputs" / "tables" / "cleaning_log_native_v1.csv"
THRESHOLDS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"
SCREENING_METRICS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_screening_metrics_native_v1.csv"
TEST_PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
MODEL_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "model_outputs"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

VARIANT_SUMMARY_FILE = TABLES_DIR / "outlier_sensitivity_variant_summary_native_v1.csv"
METRICS_FILE = TABLES_DIR / "outlier_sensitivity_metrics_native_v1.csv"
RANK_STABILITY_FILE = TABLES_DIR / "outlier_sensitivity_rank_stability_native_v1.csv"
NOTES_FILE = NOTES_DIR / "outlier_sensitivity_native_v1_notes.md"

# Caps per variant: (ber_cap, co2_cap); None means no upper cap.
VARIANTS: dict[str, tuple[float | None, float | None]] = {
    "tight": (1000.0, 300.0),
    "current": (1500.0, 500.0),
    "loose": (None, None),
}
RETRAIN_VARIANTS = ["tight", "loose"]

EXPECTED_CANONICAL_ROWS = 1_411_418
EXPECTED_CURRENT_CLEAN_ROWS = 1_151_242
EXPECTED_SPLIT_SIZES = {
    "train": 855_030,
    "validation": 108_362,
    "test": 123_994,
    "sensitivity_holdout": 63_787,
}

CANONICAL_INPUT_COLUMNS_SNAKE = {
    "countyname",
    "dwellingtypedescr",
    "year_of_construction",
    "typeofrating",
    "berrating",
    "co2rating",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "dateofassessment",
    "dateofassessment_raw",
    "dateofassessment_parsed",
}

VARIANT_KEEP_COLUMNS = [
    "canonical_row_id",
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "berrating",
    "co2rating",
    "assessment_year",
    "construction_age",
    "flag_after_ber_scale_change",
]


def load_module(filename: str, alias: str) -> Any:
    """Import a numbered src script as a module without running its main()."""
    path = SRC_DIR / filename
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def stop_with_discrepancy(message: str) -> None:
    """Stop the run loudly when a sanity check fails (hard rule 6)."""
    raise SystemExit(f"SANITY CHECK FAILED - STOPPING: {message}")


def require_file(path: Path) -> None:
    """Raise a clear error if a required input is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def format_bullets(items: list[str]) -> str:
    """Format note lines as markdown bullets."""
    if not items:
        return "- Not available"
    return "\n".join(f"- {item}" for item in items)


def variant_rows_file(variant: str) -> Path:
    """Per-variant row membership parquet path."""
    return MODEL_OUTPUTS_DIR / f"outlier_variant_rows_{variant}_native_v1.parquet"


def variant_model_file(s17: Any, variant: str, target_name: str) -> Path:
    """Per-variant retrained HGB model path."""
    short = s17.TARGET_SHORT_NAMES[target_name]
    return MODELS_DIR / f"model_a_hgb_{short}_{variant}_outlier_native_v1.joblib"


def load_shared_preprocessed_canonical(s14: Any) -> pd.DataFrame:
    """Load the needed canonical columns and run script 14's shared steps.

    Runs everything up to and including add_cleaning_flags (which precedes any
    row removal), with a canonical_row_id carrying the original row position.
    """
    schema_names = pq.read_schema(NATIVE_CANONICAL_FILE).names
    columns = [name for name in schema_names if s14.snake_case(name) in CANONICAL_INPUT_COLUMNS_SNAKE]
    print(f"Loading canonical subset ({len(columns)} columns): {NATIVE_CANONICAL_FILE}")
    frame = pd.read_parquet(NATIVE_CANONICAL_FILE, columns=columns)
    if len(frame) != EXPECTED_CANONICAL_ROWS:
        stop_with_discrepancy(f"canonical rows {len(frame):,} != {EXPECTED_CANONICAL_ROWS:,}")

    frame = s14.standardise_column_names(frame)
    frame = s14.ensure_columns(frame, s14.CORE_REQUIRED_COLUMNS)
    frame = s14.clean_text_columns(frame)
    frame = s14.coerce_numeric_columns(frame)
    frame = s14.parse_or_verify_dates(frame)
    frame = s14.add_cleaning_flags(frame)
    frame["canonical_row_id"] = np.arange(len(frame), dtype=np.int64)
    return frame


def variant_keep_mask(
    frame: pd.DataFrame, ber_cap: float | None, co2_cap: float | None
) -> tuple[pd.Series, int, int]:
    """Replay script 14's row-filter steps 1-10 with parametrised target caps.

    Returns the keep mask plus rows removed by each cap, counted at the same
    sequence position as cleaning steps 5 and 6 (after steps 1-4).
    """
    base = (
        frame["flag_existing_rating"]
        & ~(frame["flag_ber_missing"] | frame["flag_co2_missing"])
        & ~frame["flag_ber_nonpositive"]
        & ~frame["flag_co2_negative"]
    )
    ber_over = (
        frame["berrating"].gt(ber_cap).fillna(False)
        if ber_cap is not None
        else pd.Series(False, index=frame.index)
    )
    co2_over = (
        frame["co2rating"].gt(co2_cap).fillna(False)
        if co2_cap is not None
        else pd.Series(False, index=frame.index)
    )
    removed_by_ber_cap = int((base & ber_over).sum())
    removed_by_co2_cap = int((base & ~ber_over & co2_over).sum())
    keep = (
        base
        & ~ber_over
        & ~co2_over
        & ~(frame["flag_floor_area_missing"] | frame["flag_floor_area_nonpositive"])
        & ~frame["flag_floor_area_extreme_high"]
        & ~frame["flag_future_construction_year"]
        & ~frame["flag_assessment_year_invalid"]
    )
    return keep.fillna(False), removed_by_ber_cap, removed_by_co2_cap


def build_variant(
    s14: Any, shared: pd.DataFrame, variant: str
) -> tuple[pd.DataFrame, int, int]:
    """Build one cleaning variant (rows + engineered features, slim columns)."""
    ber_cap, co2_cap = VARIANTS[variant]
    keep, removed_by_ber_cap, removed_by_co2_cap = variant_keep_mask(shared, ber_cap, co2_cap)
    frame = shared.loc[keep].copy()
    frame = s14.add_engineered_variables(frame)
    frame = frame[VARIANT_KEEP_COLUMNS].copy()
    print(
        f"Variant '{variant}' (BER cap {ber_cap}, CO2 cap {co2_cap}): {len(frame):,} rows; "
        f"cap removals BER {removed_by_ber_cap:,} / CO2 {removed_by_co2_cap:,}"
    )
    return frame, removed_by_ber_cap, removed_by_co2_cap


def verify_current_variant(
    current: pd.DataFrame, removed_by_ber_cap: int, removed_by_co2_cap: int
) -> None:
    """Verify the replayed current variant reproduces the existing cleaned file."""
    if len(current) != EXPECTED_CURRENT_CLEAN_ROWS:
        stop_with_discrepancy(
            f"replayed current variant has {len(current):,} rows, expected {EXPECTED_CURRENT_CLEAN_ROWS:,}"
        )

    log = pd.read_csv(CLEANING_LOG_FILE)
    logged_ber = int(log.loc[log["step_number"].eq(5), "rows_removed"].iloc[0])
    logged_co2 = int(log.loc[log["step_number"].eq(6), "rows_removed"].iloc[0])
    if removed_by_ber_cap != logged_ber or removed_by_co2_cap != logged_co2:
        stop_with_discrepancy(
            f"current cap removals (BER {removed_by_ber_cap:,}, CO2 {removed_by_co2_cap:,}) do not match "
            f"cleaning log (BER {logged_ber:,}, CO2 {logged_co2:,})"
        )

    cleaned = pd.read_parquet(CLEAN_FILE, columns=["berrating", "co2rating"])
    if len(cleaned) != len(current):
        stop_with_discrepancy("cleaned file row count does not match replayed current variant")
    if not np.allclose(cleaned["berrating"].to_numpy(), current["berrating"].to_numpy()):
        stop_with_discrepancy("replayed current variant berrating values do not match the cleaned file order")
    if not np.allclose(cleaned["co2rating"].to_numpy(), current["co2rating"].to_numpy()):
        stop_with_discrepancy("replayed current variant co2rating values do not match the cleaned file order")
    print(
        "Current variant verified against cleaned file: row count, cap removal counts, "
        "and berrating/co2rating value order all match."
    )


def to_modelling_view(s17: Any, frame: pd.DataFrame) -> pd.DataFrame:
    """Replicate script 17's modelling-view preparation on a variant frame."""
    df = frame.copy()
    age = pd.to_numeric(df["construction_age"], errors="coerce")
    df = df.loc[~(age < 0)].copy()
    for column in s17.CATEGORICAL_FEATURES:
        df[column] = df[column].astype("object").where(df[column].notna(), "Missing")
    for column in ["berrating", "co2rating", "groundfloorarea_sq_m", "assessment_year"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = s17.assign_splits(df)
    return df


def add_variant_thresholds_and_targets(
    s17: Any, df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute training-set thresholds and binary targets for one variant.

    Same quantile rule as script 17's create_thresholds_and_targets, but
    without writing to the persisted thresholds CSV (which must not change).
    """
    train = df.loc[df["split"].eq("train")]
    thresholds: dict[str, float] = {}
    for target_name in s17.BINARY_TARGETS:
        continuous = s17.TARGET_TO_CONTINUOUS[target_name]
        threshold = float(train[continuous].quantile(s17.TARGET_QUANTILES[target_name]))
        thresholds[target_name] = threshold
        df[target_name] = (df[continuous] >= threshold).astype(int)
    return df, thresholds


def verify_current_modelling_view(df: pd.DataFrame, thresholds: dict[str, float]) -> None:
    """Verify split sizes and recomputed thresholds for the current variant."""
    split_counts = df["split"].value_counts().to_dict()
    for split_name, expected in EXPECTED_SPLIT_SIZES.items():
        actual = int(split_counts.get(split_name, 0))
        if actual != expected:
            stop_with_discrepancy(f"current split {split_name} has {actual:,} rows, expected {expected:,}")

    persisted = pd.read_csv(THRESHOLDS_FILE)
    for target_name, recomputed in thresholds.items():
        stored = float(persisted.loc[persisted["target_name"].eq(target_name), "threshold_value"].iloc[0])
        if abs(recomputed - stored) > 1e-6:
            stop_with_discrepancy(
                f"current threshold for {target_name} recomputed as {recomputed:.6f}, persisted {stored:.6f}"
            )
    print("Current modelling view verified: split sizes and all four thresholds match persisted values.")


def score_metrics_row(
    s17: Any,
    variant: str,
    target_name: str,
    metric_source: str,
    y_true: pd.Series,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """One test-split metric row using script 17's metric helpers."""
    y = np.asarray(y_true).astype(int)
    row: dict[str, Any] = {
        "variant": variant,
        "split": "test",
        "model_name": "HistGradientBoostingClassifier",
        "target_name": target_name,
        "metric_source": metric_source,
        "n_rows": len(y),
        "realised_positive_count": int(y.sum()),
        "realised_positive_rate": float(y.mean()) if len(y) else np.nan,
        "roc_auc": s17.safe_roc_auc(y_true, y_score),
        "average_precision": s17.safe_average_precision(y_true, y_score),
    }
    row.update(s17.top_fraction_metrics(y_true, y_score, 0.10))
    row.update(s17.top_fraction_metrics(y_true, y_score, 0.20))
    return row


def current_test_scores(s17: Any, current: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load saved current-model test scores and recompute baseline metrics."""
    predictions = pd.read_parquet(TEST_PREDICTIONS_FILE)
    if len(predictions) != EXPECTED_SPLIT_SIZES["test"]:
        stop_with_discrepancy(f"test predictions rows {len(predictions):,} != {EXPECTED_SPLIT_SIZES['test']:,}")

    # row_id_original is the positional index of the cleaned file, which maps
    # 1:1 onto the replayed current variant's row order.
    current_ids = current["canonical_row_id"].to_numpy()
    predictions = predictions.copy()
    predictions["canonical_row_id"] = current_ids[predictions["row_id_original"].to_numpy()]

    existing = pd.read_csv(SCREENING_METRICS_FILE)
    existing_hgb_test = existing.loc[
        existing["model_name"].eq("HistGradientBoostingClassifier") & existing["split"].eq("test")
    ]

    rows: list[dict[str, Any]] = []
    for target_name in s17.BINARY_TARGETS:
        score_column = f"pred_proba_hgb_{target_name}"
        row = score_metrics_row(
            s17,
            "current",
            target_name,
            "recomputed_from_saved_predictions",
            predictions[target_name],
            predictions[score_column].to_numpy(),
        )
        reference = existing_hgb_test.loc[existing_hgb_test["target_name"].eq(target_name)]
        if reference.empty:
            stop_with_discrepancy(f"no existing test metrics for {target_name} to cross-check against")
        for metric in ["recall_at_top_20_percent", "precision_at_top_20_percent"]:
            mine = float(row[metric])
            theirs = float(reference[metric].iloc[0])
            if abs(mine - theirs) > 1e-8:
                stop_with_discrepancy(
                    f"current {target_name} {metric}: recomputed {mine} != existing {theirs}"
                )
        rows.append(row)
    print("Current baseline test metrics recomputed and cross-checked against the existing screening table.")
    return predictions, rows


def fit_and_score_variant(
    s17: Any, variant: str, df: pd.DataFrame
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Retrain the HGB classifier per target on one variant and score its test split."""
    train = df.loc[df["split"].eq("train")]
    test = df.loc[df["split"].eq("test")]
    score_frame = test[["canonical_row_id"]].copy()

    rows: list[dict[str, Any]] = []
    for target_name in s17.BINARY_TARGETS:
        model = dict(s17.classifier_specs())["hgb"]
        print(f"Training HGB [{variant}] {target_name} on {len(train):,} rows...")
        model.fit(train[s17.MAIN_FEATURES], train[target_name])
        joblib.dump(model, variant_model_file(s17, variant, target_name))
        scores = s17.get_probability(model, test[s17.MAIN_FEATURES])
        score_frame[f"score_{target_name}"] = scores
        rows.append(
            score_metrics_row(s17, variant, target_name, "retrained_this_script", test[target_name], scores)
        )
    return rows, score_frame


def jaccard_top_fraction(scores_a: np.ndarray, scores_b: np.ndarray, ids: np.ndarray, fraction: float) -> float:
    """Jaccard overlap of the top-fraction selections within a common universe."""
    n_rows = len(ids)
    selected_count = max(1, int(math.ceil(n_rows * fraction)))
    top_a = set(ids[np.argsort(-scores_a, kind="mergesort")[:selected_count]])
    top_b = set(ids[np.argsort(-scores_b, kind="mergesort")[:selected_count]])
    union = top_a | top_b
    return len(top_a & top_b) / len(union) if union else np.nan


def create_rank_stability(
    s17: Any,
    score_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Spearman and Jaccard stability across variants on common test rows."""
    common_ids = set(score_frames["tight"]["canonical_row_id"])
    for variant in ["current", "loose"]:
        if not common_ids.issubset(set(score_frames[variant]["canonical_row_id"])):
            stop_with_discrepancy(
                f"tight test rows are not a subset of {variant} test rows; variants are not nested as expected"
            )

    aligned = {
        variant: frame.loc[frame["canonical_row_id"].isin(common_ids)]
        .sort_values("canonical_row_id")
        .reset_index(drop=True)
        for variant, frame in score_frames.items()
    }
    ids = aligned["tight"]["canonical_row_id"].to_numpy()

    rows: list[dict[str, Any]] = []
    pairs = [("tight", "current"), ("current", "loose"), ("tight", "loose")]
    for target_name in s17.BINARY_TARGETS:
        column = f"score_{target_name}"
        for variant_a, variant_b in pairs:
            scores_a = aligned[variant_a][column].to_numpy()
            scores_b = aligned[variant_b][column].to_numpy()
            result = spearmanr(scores_a, scores_b)
            spearman = float(getattr(result, "statistic", result[0]))
            rows.append(
                {
                    "target_name": target_name,
                    "variant_pair": f"{variant_a}_vs_{variant_b}",
                    "n_common_test_rows": len(ids),
                    "spearman_rank_correlation": spearman,
                    "jaccard_top_20_percent": jaccard_top_fraction(scores_a, scores_b, ids, 0.20),
                    "jaccard_top_10_percent": jaccard_top_fraction(scores_a, scores_b, ids, 0.10),
                    "common_universe_note": "common rows = tight-variant test rows (variants are nested filters)",
                }
            )
    return pd.DataFrame(rows)


def write_notes(
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    stability: pd.DataFrame,
) -> None:
    """Write the outlier-sensitivity markdown note with an explicit verdict."""
    top20_targets = ["high_ber_top_20_percent", "high_co2_top_20_percent"]

    summary_lines = []
    for _, row in summary.iterrows():
        summary_lines.append(
            f"`{row['variant']}` (BER cap {row['ber_cap']}, CO2 cap {row['co2_cap']}): "
            f"{row['rows_after_cleaning']:,} cleaned rows; cap removals BER {row['rows_removed_by_ber_cap']:,} "
            f"/ CO2 {row['rows_removed_by_co2_cap']:,}; train thresholds top-20 BER "
            f"{row['threshold_high_ber_top_20_percent']:.2f}, top-20 CO2 {row['threshold_high_co2_top_20_percent']:.2f}"
        )

    metric_lines = []
    for target_name in top20_targets:
        for variant in ["tight", "current", "loose"]:
            row = metrics.loc[metrics["target_name"].eq(target_name) & metrics["variant"].eq(variant)]
            if row.empty:
                continue
            row = row.iloc[0]
            metric_lines.append(
                f"`{target_name}` / `{variant}`: recall@20 {row['recall_at_top_20_percent']:.4f}, "
                f"precision@20 {row['precision_at_top_20_percent']:.4f}, PR-AUC {row['average_precision']:.4f}, "
                f"ROC-AUC {row['roc_auc']:.4f} (test prevalence {row['realised_positive_rate']:.4f})"
            )

    stability_top20 = stability.loc[stability["target_name"].isin(top20_targets)]
    stability_lines = [
        f"`{row['target_name']}` / `{row['variant_pair']}`: Spearman {row['spearman_rank_correlation']:.4f}, "
        f"top-20% Jaccard {row['jaccard_top_20_percent']:.4f}, top-10% Jaccard {row['jaccard_top_10_percent']:.4f}"
        for _, row in stability_top20.iterrows()
    ]

    recall_spread = []
    for target_name in top20_targets:
        values = metrics.loc[metrics["target_name"].eq(target_name), "recall_at_top_20_percent"]
        recall_spread.append(float(values.max() - values.min()))
    max_recall_spread = max(recall_spread)
    min_spearman = float(stability_top20["spearman_rank_correlation"].min())
    min_jaccard = float(stability_top20["jaccard_top_20_percent"].min())

    robust = min_spearman >= 0.98 and min_jaccard >= 0.90 and max_recall_spread <= 0.02
    if robust:
        verdict = (
            "VERDICT: the screening conclusions are ROBUST to the outlier-cap choice. Across tight "
            f"(1000/300), current (1500/500) and loose (uncapped) variants, the lowest Spearman rank "
            f"correlation of test scores is {min_spearman:.4f}, the lowest top-20% Jaccard overlap is "
            f"{min_jaccard:.4f}, and recall@20 varies by at most {max_recall_spread:.4f}. The cap choice "
            "removes a tiny number of extreme records and does not change which dwellings the screen selects."
        )
    else:
        verdict = (
            "VERDICT - WARNING: the screening results are SENSITIVE to the outlier-cap choice "
            f"(min Spearman {min_spearman:.4f}, min top-20% Jaccard {min_jaccard:.4f}, max recall@20 spread "
            f"{max_recall_spread:.4f}). This must be flagged prominently in the dissertation and the cap "
            "choice justified explicitly."
        )

    notes = f"""# Outlier-Filter Sensitivity Check Native V1 Notes

## 1. Purpose

Tests whether the native_v1 screening results depend on the target outlier caps used in
cleaning (current rule: BerRating > 1500 and CO2Rating > 500 removed). Script:
`src/21_outlier_sensitivity_native_v1.py`.

## 2. Design

Three cleaning variants were rebuilt from the canonical parquet changing ONLY the target
caps; every other cleaning rule was replayed identically by importing script 14's
preprocessing functions. The current variant was verified to reproduce the existing
cleaned file exactly (row count {EXPECTED_CURRENT_CLEAN_ROWS:,}, cap-removal counts from the cleaning
log, value order, split sizes, and all four persisted training thresholds) before any
variant was used. The current baseline model was NOT retrained: its metrics are
recomputed from the saved test predictions and cross-checked against the existing
screening table. Tight and loose variants retrain the same HGB specification
(`classifier_specs()` from script 17, random_state 42) on their own train split with
their own training-set thresholds.

## 3. Variants

{format_bullets(summary_lines)}

Full per-variant detail: `outputs/tables/outlier_sensitivity_variant_summary_native_v1.csv`.

## 4. Test-Split Screening Metrics

{format_bullets(metric_lines)}

All four targets (including top-10, retrained as well since training cost was small):
`outputs/tables/outlier_sensitivity_metrics_native_v1.csv`.

## 5. Rank Stability Across Variants

Computed on the test rows common to all variants (= the tight variant's test rows,
since the variants are nested filters). Spearman is on raw model scores; Jaccard is on
the top-20% / top-10% selections within the common universe.

{format_bullets(stability_lines)}

Full table: `outputs/tables/outlier_sensitivity_rank_stability_native_v1.csv`.

## 6. Verdict

{verdict}

## 7. Caveats

- Thresholds for tight/loose are recomputed from each variant's own training split (by
  design, since the cap changes the training distribution); the persisted current
  thresholds were not modified.
- Retrained variant models are saved separately as
  `outputs/models/model_a_hgb_<target>_<variant>_outlier_native_v1.joblib` and do not
  replace the production Model A artefacts.
- Variant row memberships (canonical_row_id with ratings) are saved to
  `outputs/model_outputs/outlier_variant_rows_<variant>_native_v1.parquet` for reuse by
  the priority-score cap-interaction sensitivity check.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")
    print(f"Notes saved: {NOTES_FILE}")


def main() -> None:
    """Run the outlier-filter sensitivity check."""
    for path in [
        NATIVE_CANONICAL_FILE,
        CLEAN_FILE,
        CLEANING_LOG_FILE,
        THRESHOLDS_FILE,
        SCREENING_METRICS_FILE,
        TEST_PREDICTIONS_FILE,
    ]:
        require_file(path)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    s14 = load_module("14_create_clean_dataset_from_native_v1.py", "clean_native_v1")
    s17 = load_module("17_rerun_model_a_native_v1.py", "model_a_native_v1")

    shared = load_shared_preprocessed_canonical(s14)

    variants: dict[str, pd.DataFrame] = {}
    cap_removals: dict[str, tuple[int, int]] = {}
    for variant in VARIANTS:
        frame, removed_ber, removed_co2 = build_variant(s14, shared, variant)
        variants[variant] = frame
        cap_removals[variant] = (removed_ber, removed_co2)
    del shared

    verify_current_variant(variants["current"], *cap_removals["current"])

    for variant, frame in variants.items():
        frame[["canonical_row_id", "berrating", "co2rating", "assessment_year", "construction_age"]].to_parquet(
            variant_rows_file(variant), index=False
        )
        print(f"Variant row membership saved: {variant_rows_file(variant)}")

    summary_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    score_frames: dict[str, pd.DataFrame] = {}

    for variant, frame in variants.items():
        df = to_modelling_view(s17, frame)
        df, thresholds = add_variant_thresholds_and_targets(s17, df)
        if variant == "current":
            verify_current_modelling_view(df, thresholds)

        split_counts = df["split"].value_counts().to_dict()
        test = df.loc[df["split"].eq("test")]
        ber_cap, co2_cap = VARIANTS[variant]
        summary_row: dict[str, Any] = {
            "variant": variant,
            "ber_cap": ber_cap if ber_cap is not None else "none",
            "co2_cap": co2_cap if co2_cap is not None else "none",
            "rows_after_cleaning": len(frame),
            "rows_removed_by_ber_cap": cap_removals[variant][0],
            "rows_removed_by_co2_cap": cap_removals[variant][1],
            "modelling_rows": len(df),
            "train_rows": int(split_counts.get("train", 0)),
            "validation_rows": int(split_counts.get("validation", 0)),
            "test_rows": int(split_counts.get("test", 0)),
            "holdout_rows": int(split_counts.get("sensitivity_holdout", 0)),
        }
        for target_name in s17.BINARY_TARGETS:
            summary_row[f"threshold_{target_name}"] = thresholds[target_name]
            summary_row[f"test_prevalence_{target_name}"] = float(test[target_name].mean())
        summary_rows.append(summary_row)

        if variant == "current":
            predictions, current_rows = current_test_scores(s17, variants["current"])
            metric_rows.extend(current_rows)
            score_frame = predictions[["canonical_row_id"]].copy()
            for target_name in s17.BINARY_TARGETS:
                score_frame[f"score_{target_name}"] = predictions[f"pred_proba_hgb_{target_name}"].to_numpy()
            score_frames["current"] = score_frame
        else:
            variant_metric_rows, score_frame = fit_and_score_variant(s17, variant, df)
            metric_rows.extend(variant_metric_rows)
            score_frames[variant] = score_frame

    summary = pd.DataFrame(summary_rows)
    metrics = pd.DataFrame(metric_rows)
    stability = create_rank_stability(s17, score_frames)

    summary.to_csv(VARIANT_SUMMARY_FILE, index=False)
    metrics.to_csv(METRICS_FILE, index=False)
    stability.to_csv(RANK_STABILITY_FILE, index=False)
    print(f"Variant summary saved: {VARIANT_SUMMARY_FILE}")
    print(f"Metrics saved: {METRICS_FILE}")
    print(f"Rank stability saved: {RANK_STABILITY_FILE}")

    write_notes(summary, metrics, stability)
    print("\nOutlier-filter sensitivity check complete. All sanity checks passed.")


if __name__ == "__main__":
    main()
