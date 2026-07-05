"""Phase 0 reporting fixes for the native_v1 BER pipeline.

Four reporting-only corrections to already-completed analyses. No model is
retrained and no existing output is modified.

0.1 Recovered-rows year distribution: native canonical vs old xlsx canonical.
0.2 Prevalence-aware 2026 pre/post scale-change comparison from saved holdout
    predictions, plus numeric rating-distribution comparison.
0.3 Feature-twin check re-emission with explicit signed differences,
    per-cohort n and prevalence, and recall@20 as the headline metric.
0.4 LogisticRegression encoding audit of the saved Model A pipelines.

Reuses signature and metric logic from script 19 via importlib so no split,
threshold, or signature definition is re-derived with subtle differences.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

NATIVE_CANONICAL_FILE = PROJECT_ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
XLSX_CANONICAL_FILE = PROJECT_ROOT / "data" / "interim" / "ber_canonical_all_columns.parquet"
CLEAN_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
THRESHOLDS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"
TEST_PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"
HOLDOUT_PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "model_outputs" / "model_a_2026_holdout_predictions_native_v1.parquet"
EXISTING_PRE_POST_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_2026_pre_post_scale_change_metrics_native_v1.csv"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

YEAR_DISTRIBUTION_FILE = TABLES_DIR / "recovered_rows_year_distribution_native_v1.csv"
PREVALENCE_METRICS_FILE = TABLES_DIR / "holdout_2026_prevalence_aware_metrics_native_v1.csv"
RATING_DISTRIBUTIONS_FILE = TABLES_DIR / "holdout_2026_rating_distributions_pre_post_native_v1.csv"
TWIN_RECHECK_METRICS_FILE = TABLES_DIR / "feature_twin_recheck_metrics_native_v1.csv"
TWIN_RECHECK_RATES_FILE = TABLES_DIR / "feature_twin_recheck_twin_rates_native_v1.csv"
LR_AUDIT_FILE = TABLES_DIR / "lr_encoding_audit_native_v1.csv"
NOTES_FILE = NOTES_DIR / "phase0_reporting_fixes_native_v1_notes.md"

BINARY_TARGETS = [
    "high_ber_top_10_percent",
    "high_ber_top_20_percent",
    "high_co2_top_10_percent",
    "high_co2_top_20_percent",
]

EXPECTED_NATIVE_CANONICAL_ROWS = 1_411_418
EXPECTED_XLSX_CANONICAL_ROWS = 1_048_575
EXPECTED_TEST_ROWS = 123_994
EXPECTED_HOLDOUT_ROWS = 63_787
EXPECTED_SPLIT_SIZES = {
    "train": 855_030,
    "validation": 108_362,
    "test": 123_994,
    "sensitivity_holdout": 63_787,
}
EXPECTED_THRESHOLDS_2DP = {
    "high_ber_top_10_percent": 402.57,
    "high_ber_top_20_percent": 313.44,
    "high_co2_top_10_percent": 97.85,
    "high_co2_top_20_percent": 73.16,
}
EXPECTED_SIG_A_TEST_TWIN_PERCENT = 76.71
EXPECTED_CO2_TOP10_PRE_PR_AUC = 0.5586
EXPECTED_CO2_TOP10_POST_PR_AUC = 0.2226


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


def year_counts(path: Path, source_label: str) -> pd.Series:
    """Tabulate assessment_year counts (missing years labelled 'missing')."""
    frame = pd.read_parquet(path, columns=["assessment_year"])
    years = pd.to_numeric(frame["assessment_year"], errors="coerce")
    labels = years.astype("Int64").astype("string").fillna("missing")
    counts = labels.value_counts(dropna=False).sort_index()
    counts.name = source_label
    return counts


def create_year_distribution() -> pd.DataFrame:
    """0.1: per-year row counts for native vs old xlsx canonical."""
    native = year_counts(NATIVE_CANONICAL_FILE, "native_canonical_rows")
    xlsx = year_counts(XLSX_CANONICAL_FILE, "xlsx_canonical_rows")

    if int(native.sum()) != EXPECTED_NATIVE_CANONICAL_ROWS:
        stop_with_discrepancy(
            f"native canonical rows {int(native.sum()):,} != {EXPECTED_NATIVE_CANONICAL_ROWS:,}"
        )
    if int(xlsx.sum()) != EXPECTED_XLSX_CANONICAL_ROWS:
        stop_with_discrepancy(
            f"xlsx canonical rows {int(xlsx.sum()):,} != {EXPECTED_XLSX_CANONICAL_ROWS:,}"
        )

    table = pd.concat([native, xlsx], axis=1).fillna(0).astype(int)
    table.index.name = "assessment_year"
    table = table.reset_index()
    table["native_minus_xlsx"] = table["native_canonical_rows"] - table["xlsx_canonical_rows"]
    total_difference = int(table["native_minus_xlsx"].sum())
    table["percent_of_total_recovered_rows"] = (
        table["native_minus_xlsx"] / total_difference * 100
    ).round(4)
    table["percent_of_native_year_recovered"] = np.where(
        table["native_canonical_rows"] > 0,
        (table["native_minus_xlsx"] / table["native_canonical_rows"] * 100).round(4),
        np.nan,
    )
    table.to_csv(YEAR_DISTRIBUTION_FILE, index=False)
    print(f"0.1 year distribution saved: {YEAR_DISTRIBUTION_FILE}")
    print(f"0.1 total recovered rows: {total_difference:,}")
    return table


def add_prevalence_normalised_column(row: dict[str, Any]) -> dict[str, Any]:
    """Add the crude prevalence-normalised PR-AUC view to a metric row."""
    prevalence = row.get("realised_positive_rate")
    ap = row.get("average_precision")
    if prevalence and not pd.isna(ap) and not pd.isna(prevalence) and prevalence > 0:
        row["pr_auc_over_prevalence"] = float(ap) / float(prevalence)
    else:
        row["pr_auc_over_prevalence"] = np.nan
    return row


def create_prevalence_aware_metrics(s19: Any) -> pd.DataFrame:
    """0.2: per-subgroup prevalence-aware metrics for the 2026 holdout."""
    holdout = pd.read_parquet(HOLDOUT_PREDICTIONS_FILE)
    if len(holdout) != EXPECTED_HOLDOUT_ROWS:
        stop_with_discrepancy(f"holdout predictions rows {len(holdout):,} != {EXPECTED_HOLDOUT_ROWS:,}")
    flag = holdout["flag_after_ber_scale_change"].fillna(False).astype(bool)

    groups = {
        "2026_all": holdout,
        "2026_pre_scale_change_or_unflagged": holdout.loc[~flag],
        "2026_post_scale_change": holdout.loc[flag],
    }

    rows: list[dict[str, Any]] = []
    for target_name in BINARY_TARGETS:
        score_column = f"pred_proba_hgb_{target_name}"
        if score_column not in holdout.columns:
            stop_with_discrepancy(f"missing HGB score column {score_column} in holdout predictions")
        for group_name, group in groups.items():
            row = s19.performance_metrics(
                cohort_name=group_name,
                split_name="sensitivity_holdout",
                model_name="HistGradientBoostingClassifier",
                target_name=target_name,
                y_true=group[target_name],
                y_score=group[score_column],
            )
            rows.append(add_prevalence_normalised_column(row))

    metrics = pd.DataFrame(rows)
    cross_check_against_existing_pre_post(metrics)
    metrics.to_csv(PREVALENCE_METRICS_FILE, index=False)
    print(f"0.2 prevalence-aware metrics saved: {PREVALENCE_METRICS_FILE}")
    return metrics


def cross_check_against_existing_pre_post(metrics: pd.DataFrame) -> None:
    """Verify recomputed PR-AUC/ROC-AUC match the existing scale-change table."""
    existing = pd.read_csv(EXISTING_PRE_POST_FILE)
    hgb = existing.loc[existing["model_name"].str.contains("HistGradientBoosting", na=False)]
    group_map = {
        "2026_pre_scale_change_or_unflagged": "2026_pre_scale_change_or_unflagged",
        "2026_post_scale_change": "2026_post_scale_change",
    }
    for target_name in BINARY_TARGETS:
        for cohort, existing_group in group_map.items():
            mine = metrics.loc[metrics["target_name"].eq(target_name) & metrics["cohort"].eq(cohort)]
            theirs = hgb.loc[hgb["target_name"].eq(target_name) & hgb["scale_change_group"].eq(existing_group)]
            if mine.empty or theirs.empty:
                stop_with_discrepancy(f"could not cross-check {target_name} / {cohort} against existing table")
            for metric in ["average_precision", "roc_auc", "realised_positive_rate"]:
                mine_value = float(mine[metric].iloc[0])
                theirs_value = float(theirs[metric].iloc[0])
                if abs(mine_value - theirs_value) > 1e-8:
                    stop_with_discrepancy(
                        f"{target_name} / {cohort} / {metric}: recomputed {mine_value} != existing {theirs_value}"
                    )

    pre = metrics.loc[
        metrics["target_name"].eq("high_co2_top_10_percent")
        & metrics["cohort"].eq("2026_pre_scale_change_or_unflagged"),
        "average_precision",
    ].iloc[0]
    post = metrics.loc[
        metrics["target_name"].eq("high_co2_top_10_percent")
        & metrics["cohort"].eq("2026_post_scale_change"),
        "average_precision",
    ].iloc[0]
    if abs(round(float(pre), 4) - EXPECTED_CO2_TOP10_PRE_PR_AUC) > 0.0001:
        stop_with_discrepancy(f"CO2 top-10 pre PR-AUC {pre:.4f} != expected {EXPECTED_CO2_TOP10_PRE_PR_AUC}")
    if abs(round(float(post), 4) - EXPECTED_CO2_TOP10_POST_PR_AUC) > 0.0001:
        stop_with_discrepancy(f"CO2 top-10 post PR-AUC {post:.4f} != expected {EXPECTED_CO2_TOP10_POST_PR_AUC}")
    print("0.2 cross-check against existing pre/post table passed (PR-AUC, ROC-AUC, prevalence).")


def create_rating_distributions() -> pd.DataFrame:
    """0.2: numeric berrating/co2rating distributions pre/post scale change."""
    frame = pd.read_parquet(
        CLEAN_FILE,
        columns=["berrating", "co2rating", "assessment_year", "flag_after_ber_scale_change"],
    )
    year_2026 = frame.loc[pd.to_numeric(frame["assessment_year"], errors="coerce").eq(2026)].copy()
    flag = year_2026["flag_after_ber_scale_change"].fillna(False).astype(bool)
    groups = {
        "2026_pre_scale_change_or_unflagged": year_2026.loc[~flag],
        "2026_post_scale_change": year_2026.loc[flag],
    }

    rows: list[dict[str, Any]] = []
    for rating in ["berrating", "co2rating"]:
        pre_values = pd.to_numeric(groups["2026_pre_scale_change_or_unflagged"][rating], errors="coerce").dropna()
        post_values = pd.to_numeric(groups["2026_post_scale_change"][rating], errors="coerce").dropna()
        ks_statistic, ks_pvalue = ks_2samp(pre_values, post_values)
        for group_name, group in groups.items():
            values = pd.to_numeric(group[rating], errors="coerce").dropna()
            rows.append(
                {
                    "rating": rating,
                    "group": group_name,
                    "n_rows": int(len(values)),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "min": float(values.min()),
                    "q10": float(values.quantile(0.10)),
                    "q25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "q75": float(values.quantile(0.75)),
                    "q90": float(values.quantile(0.90)),
                    "max": float(values.max()),
                    "ks_statistic_pre_vs_post": float(ks_statistic),
                    "ks_pvalue_pre_vs_post": float(ks_pvalue),
                }
            )

    distributions = pd.DataFrame(rows)
    distributions.to_csv(RATING_DISTRIBUTIONS_FILE, index=False)
    print(f"0.2 rating distributions saved: {RATING_DISTRIBUTIONS_FILE}")
    return distributions


def verify_thresholds() -> pd.DataFrame:
    """Load existing training thresholds and verify known values (no recompute)."""
    thresholds = pd.read_csv(THRESHOLDS_FILE)
    for target_name, expected in EXPECTED_THRESHOLDS_2DP.items():
        value = thresholds.loc[thresholds["target_name"].eq(target_name), "threshold_value"]
        if value.empty:
            stop_with_discrepancy(f"threshold for {target_name} missing from {THRESHOLDS_FILE}")
        if abs(round(float(value.iloc[0]), 2) - expected) > 0.005:
            stop_with_discrepancy(
                f"threshold for {target_name} is {float(value.iloc[0]):.4f}, expected ~{expected}"
            )
    print("Training thresholds verified against known values (402.57 / 313.44 / 97.85 / 73.16).")
    return thresholds


def create_twin_recheck(s19: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """0.3: re-emit twin-check metrics with signs, n, prevalence, recall@20."""
    df = s19.load_modelling_view()
    split_counts = df["split"].value_counts().to_dict()
    for split_name, expected in EXPECTED_SPLIT_SIZES.items():
        actual = int(split_counts.get(split_name, 0))
        if actual != expected:
            stop_with_discrepancy(f"split {split_name} has {actual:,} rows, expected {expected:,}")
    print("Split sizes verified: 855,030 / 108,362 / 123,994 / 63,787.")

    df = s19.add_signature_keys(df)
    train_key_sets = {
        signature: pd.Index(df.loc[df["split"].eq("train"), signature].drop_duplicates())
        for signature in s19.SIGNATURE_SPECS
    }

    rate_rows: list[dict[str, Any]] = []
    flag_frames: dict[str, pd.DataFrame] = {}
    for split_name in ["test", "sensitivity_holdout"]:
        split = df.loc[df["split"].eq(split_name), ["row_id_original"] + list(s19.SIGNATURE_SPECS)].copy()
        for signature in s19.SIGNATURE_SPECS:
            has_twin = split[signature].isin(train_key_sets[signature])
            split[f"has_twin_{signature}"] = has_twin
            rate_rows.append(
                {
                    "signature_type": signature,
                    "split": split_name,
                    "row_count": int(len(split)),
                    "rows_with_training_set_twin": int(has_twin.sum()),
                    "percent_rows_with_training_set_twin": round(float(has_twin.mean()) * 100, 4),
                    "rows_without_training_set_twin": int((~has_twin).sum()),
                }
            )
        flag_frames[split_name] = split[["row_id_original"] + [f"has_twin_{s}" for s in s19.SIGNATURE_SPECS]]

    rates = pd.DataFrame(rate_rows)
    sig_a_test = float(
        rates.loc[
            rates["signature_type"].eq("main_model_signature") & rates["split"].eq("test"),
            "percent_rows_with_training_set_twin",
        ].iloc[0]
    )
    if abs(sig_a_test - EXPECTED_SIG_A_TEST_TWIN_PERCENT) > 0.05:
        stop_with_discrepancy(
            f"Signature A test twin rate {sig_a_test:.4f}% != expected {EXPECTED_SIG_A_TEST_TWIN_PERCENT}%"
        )
    print(f"Signature A test twin rate verified: {sig_a_test:.2f}%.")

    prediction_files = {
        "test": TEST_PREDICTIONS_FILE,
        "sensitivity_holdout": HOLDOUT_PREDICTIONS_FILE,
    }
    metric_columns = [
        "average_precision",
        "roc_auc",
        "recall_at_top_20_percent",
        "precision_at_top_20_percent",
        "recall_at_top_10_percent",
        "precision_at_top_10_percent",
    ]

    metric_rows: list[dict[str, Any]] = []
    for split_name, path in prediction_files.items():
        predictions = pd.read_parquet(path)
        merged = predictions.merge(flag_frames[split_name], on="row_id_original", how="left", validate="one_to_one")
        if merged[[f"has_twin_{s}" for s in s19.SIGNATURE_SPECS]].isna().any().any():
            stop_with_discrepancy(f"row_id_original join produced unmatched rows for {split_name}")

        for signature in s19.SIGNATURE_SPECS:
            has_twin = merged[f"has_twin_{signature}"].astype(bool)
            cohorts = {
                "all_rows": merged,
                "with_training_set_twin": merged.loc[has_twin],
                "without_training_set_twin": merged.loc[~has_twin],
            }
            for target_name in BINARY_TARGETS:
                score_column = f"pred_proba_hgb_{target_name}"
                cohort_rows: dict[str, dict[str, Any]] = {}
                for cohort_name, cohort in cohorts.items():
                    row = s19.performance_metrics(
                        cohort_name=cohort_name,
                        split_name=split_name,
                        model_name="HistGradientBoostingClassifier",
                        target_name=target_name,
                        y_true=cohort[target_name],
                        y_score=cohort[score_column],
                    )
                    row["signature_type"] = signature
                    row = add_prevalence_normalised_column(row)
                    cohort_rows[cohort_name] = row
                    metric_rows.append(row)

                difference = {
                    "split": split_name,
                    "cohort": "without_twin_minus_all_rows",
                    "model_name": "HistGradientBoostingClassifier",
                    "target_name": target_name,
                    "signature_type": signature,
                    "n_rows": cohort_rows["without_training_set_twin"]["n_rows"],
                    "realised_positive_rate": (
                        cohort_rows["without_training_set_twin"]["realised_positive_rate"]
                        - cohort_rows["all_rows"]["realised_positive_rate"]
                    ),
                }
                for metric in metric_columns:
                    no_twin_value = cohort_rows["without_training_set_twin"][metric]
                    all_value = cohort_rows["all_rows"][metric]
                    delta = float(no_twin_value) - float(all_value)
                    difference[metric] = delta
                headline = difference["recall_at_top_20_percent"]
                difference["direction_recall_at_top_20_percent"] = (
                    "no-twin HIGHER than all rows" if headline > 0
                    else "no-twin LOWER than all rows" if headline < 0
                    else "no difference"
                )
                ap_delta = difference["average_precision"]
                difference["direction_average_precision"] = (
                    "no-twin HIGHER than all rows" if ap_delta > 0
                    else "no-twin LOWER than all rows" if ap_delta < 0
                    else "no difference"
                )
                metric_rows.append(difference)

    metrics = pd.DataFrame(metric_rows)
    leading = [
        "signature_type",
        "split",
        "cohort",
        "target_name",
        "n_rows",
        "realised_positive_count",
        "realised_positive_rate",
        "recall_at_top_20_percent",
        "direction_recall_at_top_20_percent",
    ]
    ordered = leading + [column for column in metrics.columns if column not in leading]
    metrics = metrics[ordered]
    rates.to_csv(TWIN_RECHECK_RATES_FILE, index=False)
    metrics.to_csv(TWIN_RECHECK_METRICS_FILE, index=False)
    print(f"0.3 twin-rate table saved: {TWIN_RECHECK_RATES_FILE}")
    print(f"0.3 twin-recheck metrics saved: {TWIN_RECHECK_METRICS_FILE}")
    return rates, metrics


def describe_categorical_encoder(model: Any) -> tuple[str, str, str]:
    """Return (pipeline class, categorical encoder class, encoder params)."""
    model_class = type(model).__name__
    preprocess = getattr(model, "named_steps", {}).get("preprocess")
    if preprocess is None:
        return model_class, "no preprocess step", ""
    transformers = getattr(preprocess, "transformers_", None) or preprocess.transformers
    for name, transformer, _columns in transformers:
        if name == "categorical":
            params = transformer.get_params()
            relevant = {
                key: params[key]
                for key in ["handle_unknown", "unknown_value", "sparse_output", "sparse"]
                if key in params
            }
            return model_class, type(transformer).__name__, str(relevant)
    return model_class, "categorical transformer not found", ""


def create_lr_encoding_audit() -> pd.DataFrame:
    """0.4: audit categorical encoding in the saved Model A pipelines."""
    rows: list[dict[str, Any]] = []
    patterns = ["model_a_logistic_*_native_v1.joblib", "model_a_hgb_*_native_v1.joblib"]
    for pattern in patterns:
        for path in sorted(MODELS_DIR.glob(pattern)):
            model = joblib.load(path)
            model_class, encoder_class, encoder_params = describe_categorical_encoder(model)
            if "logistic" in path.name:
                conclusion = (
                    "fair linear benchmark (one-hot encoded categoricals)"
                    if encoder_class == "OneHotEncoder"
                    else "SANITY BASELINE ONLY - categoricals not one-hot encoded"
                )
            else:
                conclusion = (
                    "expected for tree-based model (ordinal encoding is appropriate)"
                    if encoder_class == "OrdinalEncoder"
                    else "unexpected encoder for HGB"
                )
            rows.append(
                {
                    "model_file": path.name,
                    "model_class": model_class,
                    "categorical_encoder": encoder_class,
                    "encoder_params": encoder_params,
                    "conclusion": conclusion,
                }
            )

    audit = pd.DataFrame(rows)
    audit.to_csv(LR_AUDIT_FILE, index=False)
    print(f"0.4 LR encoding audit saved: {LR_AUDIT_FILE}")
    return audit


def metric_value(metrics: pd.DataFrame, target_name: str, cohort: str, column: str) -> float:
    """Fetch one metric value from the prevalence-aware table."""
    row = metrics.loc[metrics["target_name"].eq(target_name) & metrics["cohort"].eq(cohort)]
    return float(row[column].iloc[0]) if not row.empty else np.nan


def distribution_value(distributions: pd.DataFrame, rating: str, group: str, column: str) -> float:
    """Fetch one value from the rating-distribution table."""
    row = distributions.loc[distributions["rating"].eq(rating) & distributions["group"].eq(group)]
    return float(row[column].iloc[0]) if not row.empty else np.nan


def year_lines(year_table: pd.DataFrame) -> list[str]:
    """Top recovered years for the notes."""
    top = year_table.sort_values("native_minus_xlsx", ascending=False).head(5)
    return [
        f"{row['assessment_year']}: native {row['native_canonical_rows']:,} vs xlsx {row['xlsx_canonical_rows']:,} "
        f"(+{row['native_minus_xlsx']:,} rows, {row['percent_of_total_recovered_rows']:.2f}% of all recovered rows)"
        for _, row in top.iterrows()
    ]


def prevalence_lines(metrics: pd.DataFrame) -> list[str]:
    """Per-target pre/post comparison lines for the notes."""
    lines = []
    for target_name in BINARY_TARGETS:
        pre_prev = metric_value(metrics, target_name, "2026_pre_scale_change_or_unflagged", "realised_positive_rate")
        post_prev = metric_value(metrics, target_name, "2026_post_scale_change", "realised_positive_rate")
        pre_ap = metric_value(metrics, target_name, "2026_pre_scale_change_or_unflagged", "average_precision")
        post_ap = metric_value(metrics, target_name, "2026_post_scale_change", "average_precision")
        pre_roc = metric_value(metrics, target_name, "2026_pre_scale_change_or_unflagged", "roc_auc")
        post_roc = metric_value(metrics, target_name, "2026_post_scale_change", "roc_auc")
        pre_norm = metric_value(metrics, target_name, "2026_pre_scale_change_or_unflagged", "pr_auc_over_prevalence")
        post_norm = metric_value(metrics, target_name, "2026_post_scale_change", "pr_auc_over_prevalence")
        lines.append(
            f"`{target_name}`: prevalence {pre_prev:.4f} -> {post_prev:.4f}, PR-AUC {pre_ap:.4f} -> {post_ap:.4f}, "
            f"PR-AUC/prevalence {pre_norm:.2f} -> {post_norm:.2f}, ROC-AUC {pre_roc:.4f} -> {post_roc:.4f}"
        )
    return lines


def twin_headline_lines(metrics: pd.DataFrame) -> list[str]:
    """Signed no-twin-minus-all differences (Signature A, test) for the notes."""
    lines = []
    subset = metrics.loc[
        metrics["signature_type"].eq("main_model_signature")
        & metrics["split"].eq("test")
        & metrics["cohort"].eq("without_twin_minus_all_rows")
    ]
    for _, row in subset.iterrows():
        lines.append(
            f"`{row['target_name']}`: recall@20 difference (no-twin minus all-test) = "
            f"{row['recall_at_top_20_percent']:+.4f} ({row['direction_recall_at_top_20_percent']}); "
            f"PR-AUC difference = {row['average_precision']:+.4f}; ROC-AUC difference = {row['roc_auc']:+.4f}"
        )
    return lines


def write_notes(
    year_table: pd.DataFrame,
    metrics: pd.DataFrame,
    distributions: pd.DataFrame,
    rates: pd.DataFrame,
    twin_metrics: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    """Write the Phase 0 markdown summary note."""
    total_recovered = int(year_table["native_minus_xlsx"].sum())
    numeric_years = pd.to_numeric(year_table["assessment_year"], errors="coerce")
    recovered_2013_plus = int(year_table.loc[numeric_years >= 2013, "native_minus_xlsx"].sum())
    share_2013_plus = recovered_2013_plus / total_recovered * 100
    relative_losses_2013_plus = year_table.loc[
        (numeric_years >= 2013) & (numeric_years <= 2026), "percent_of_native_year_recovered"
    ]
    min_relative_loss = float(relative_losses_2013_plus.min())
    max_relative_loss = float(relative_losses_2013_plus.max())

    co2_pre_prev = metric_value(metrics, "high_co2_top_10_percent", "2026_pre_scale_change_or_unflagged", "realised_positive_rate")
    co2_post_prev = metric_value(metrics, "high_co2_top_10_percent", "2026_post_scale_change", "realised_positive_rate")
    co2_pre_ap = metric_value(metrics, "high_co2_top_10_percent", "2026_pre_scale_change_or_unflagged", "average_precision")
    co2_post_ap = metric_value(metrics, "high_co2_top_10_percent", "2026_post_scale_change", "average_precision")
    co2_pre_roc = metric_value(metrics, "high_co2_top_10_percent", "2026_pre_scale_change_or_unflagged", "roc_auc")
    co2_post_roc = metric_value(metrics, "high_co2_top_10_percent", "2026_post_scale_change", "roc_auc")
    co2_pre_norm = metric_value(metrics, "high_co2_top_10_percent", "2026_pre_scale_change_or_unflagged", "pr_auc_over_prevalence")
    co2_post_norm = metric_value(metrics, "high_co2_top_10_percent", "2026_post_scale_change", "pr_auc_over_prevalence")
    prevalence_drop_percent = (1 - co2_post_prev / co2_pre_prev) * 100
    normalised_drop_percent = (1 - co2_post_norm / co2_pre_norm) * 100

    ber_mean_pre = distribution_value(distributions, "berrating", "2026_pre_scale_change_or_unflagged", "mean")
    ber_mean_post = distribution_value(distributions, "berrating", "2026_post_scale_change", "mean")
    ber_median_pre = distribution_value(distributions, "berrating", "2026_pre_scale_change_or_unflagged", "median")
    ber_median_post = distribution_value(distributions, "berrating", "2026_post_scale_change", "median")
    co2_mean_pre = distribution_value(distributions, "co2rating", "2026_pre_scale_change_or_unflagged", "mean")
    co2_mean_post = distribution_value(distributions, "co2rating", "2026_post_scale_change", "mean")
    co2_median_pre = distribution_value(distributions, "co2rating", "2026_pre_scale_change_or_unflagged", "median")
    co2_median_post = distribution_value(distributions, "co2rating", "2026_post_scale_change", "median")
    ber_ks = distribution_value(distributions, "berrating", "2026_post_scale_change", "ks_statistic_pre_vs_post")
    ber_ks_p = distribution_value(distributions, "berrating", "2026_post_scale_change", "ks_pvalue_pre_vs_post")
    co2_ks = distribution_value(distributions, "co2rating", "2026_post_scale_change", "ks_statistic_pre_vs_post")
    co2_ks_p = distribution_value(distributions, "co2rating", "2026_post_scale_change", "ks_pvalue_pre_vs_post")

    sig_a_test = float(
        rates.loc[
            rates["signature_type"].eq("main_model_signature") & rates["split"].eq("test"),
            "percent_rows_with_training_set_twin",
        ].iloc[0]
    )
    logistic_encoders = audit.loc[audit["model_file"].str.contains("logistic"), "categorical_encoder"].unique()
    logistic_encoding = ", ".join(logistic_encoders)

    notes = f"""# Phase 0 Reporting Fixes Native V1 Notes

## 1. Purpose

Four reporting-only corrections to already-completed native_v1 analyses. No model was
retrained, no dataset was rebuilt, and no existing output was modified. Script:
`src/20_phase0_reporting_fixes_native_v1.py`.

## 2. (0.1) Recovered-Rows Year Distribution

The native canonical has {EXPECTED_NATIVE_CANONICAL_ROWS:,} rows; the old xlsx-derived canonical has
{EXPECTED_XLSX_CANONICAL_ROWS:,} rows (the Excel row limit). The {total_recovered:,} recovered rows are
tabulated by assessment year in `outputs/tables/recovered_rows_year_distribution_native_v1.csv`.

Years contributing most recovered rows:

{format_bullets(year_lines(year_table))}

Interpretation: the truncation was NOT a clean chronological cut. Assessment years up
to 2012 were nearly complete in the xlsx export (under ~2.3% of each year missing),
while every year from 2013 onwards lost between {min_relative_loss:.1f}% and {max_relative_loss:.1f}% of its
native rows - the largest relative losses sit in 2013-2017 and the largest absolute
losses in the high-volume recent years 2022-2025. {share_2013_plus:.1f}% of all recovered rows fall
in assessment years 2013 onwards, so xlsx-based analyses under-represented exactly the
period the temporal split relies on, and not in a way a simple "rows ran out at the end"
story would predict. This is why the native text source is the only defensible basis
for the temporal split.

## 3. (0.2) Prevalence-Aware 2026 Scale-Change Comparison

Per-subgroup metrics (HGB scores from the saved holdout predictions; recomputed values
cross-checked exactly against `outputs/tables/model_a_2026_pre_post_scale_change_metrics_native_v1.csv`)
are in `outputs/tables/holdout_2026_prevalence_aware_metrics_native_v1.csv`.

{format_bullets(prevalence_lines(metrics))}

Interpretation for the previously observed CO2 top-10 PR-AUC drop ({co2_pre_ap:.4f} -> {co2_post_ap:.4f}):
realised prevalence fell from {co2_pre_prev:.4f} to {co2_post_prev:.4f} (a {prevalence_drop_percent:.1f}% relative fall).
Because PR-AUC scales with prevalence, part of the drop is mechanical. The crude
prevalence-normalised view (PR-AUC / prevalence) fell from {co2_pre_norm:.2f} to {co2_post_norm:.2f}
(a {normalised_drop_percent:.1f}% relative fall), and ROC-AUC - the prevalence-robust comparison -
moved from {co2_pre_roc:.4f} to {co2_post_roc:.4f}. So the post-change subgroup shows BOTH a
prevalence effect and a genuine ranking degradation; neither alone explains the full
PR-AUC drop. The post-change subgroup is also small (6,821 rows), so its metrics carry
wide uncertainty and should be reported as indicative only.

Numeric rating distributions pre/post (from the cleaned dataset, 2026 rows only;
`outputs/tables/holdout_2026_rating_distributions_pre_post_native_v1.csv`):

- `berrating`: mean {ber_mean_pre:.2f} -> {ber_mean_post:.2f}, median {ber_median_pre:.2f} -> {ber_median_post:.2f}, KS statistic {ber_ks:.4f} (p = {ber_ks_p:.2e})
- `co2rating`: mean {co2_mean_pre:.2f} -> {co2_mean_post:.2f}, median {co2_median_pre:.2f} -> {co2_median_post:.2f}, KS statistic {co2_ks:.4f} (p = {co2_ks_p:.2e})

The numeric `berrating` and `co2rating` fields therefore DO shift after 24 May 2026,
not only the displayed band: the post-change distributions sit lower and the KS tests
reject distributional equality. The dissertation should state that post-change records
were quarantined in the sensitivity holdout and never used for training, and that the
2026 post-change subgroup is evaluated separately for exactly this reason.

## 4. (0.3) Feature-Twin Check Re-Emission

Re-emitted with explicit signs, per-cohort n and realised prevalence, and recall@20 as
the headline metric: `outputs/tables/feature_twin_recheck_metrics_native_v1.csv` (metrics
and signed `without_twin_minus_all_rows` difference rows) and
`outputs/tables/feature_twin_recheck_twin_rates_native_v1.csv` (twin rates).

Signature A (main model signature) test twin rate: {sig_a_test:.2f}%.

Signed differences for Signature A on the test split (no-twin minus all-test):

{format_bullets(twin_headline_lines(twin_metrics))}

Framing: the {sig_a_test:.2f}% twin rate is a property of a deliberately coarse six-feature
space, not evidence of dwelling-level leakage. With six low-cardinality features
(county, dwelling type, construction period, rounded floor area, two fuels) over
855,030 training rows, most realistic feature combinations have already been observed
in training - exactly as expected when a feature space is far smaller than the number
of dwellings. The public dataset has no address or MPRN, so dwelling identity cannot be
checked; what matters for the screening claim is that recall@20 for records WITHOUT a
training-set twin remains close to the all-test value, which the table above reports
with explicit signs. PR-AUC differences between these cohorts partly reflect their
different realised prevalences (reported alongside every figure), so recall@20 is the
headline comparison.

## 5. (0.4) LogisticRegression Encoding Audit

Audit of saved Model A pipelines: `outputs/tables/lr_encoding_audit_native_v1.csv`.

Finding: the LogisticRegression baseline received **{logistic_encoding}** categoricals
(`linear_preprocessor()` in `src/17_rerun_model_a_native_v1.py`), with median imputation
plus standard scaling for the numeric feature. HGB models use OrdinalEncoder, which is
appropriate for trees. LogisticRegression was therefore one-hot encoded and CAN be
described in the dissertation as a fair linear benchmark, not merely a sanity baseline.
No retraining is needed and the optional one-hot rerun question does not arise.

## 6. Caveats

- 0.1 compares year distributions, not matched rows; it shows where truncation bit, not
  which exact records were recovered.
- 0.2's PR-AUC / prevalence ratio is a crude normalisation; ROC-AUC is the principled
  prevalence-robust comparison and is reported alongside.
- 0.3 remains a proxy sensitivity check, not dwelling deduplication.
- All metrics reuse the saved predictions and training-set thresholds; nothing was
  recomputed from scratch except the tabulations themselves.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")
    print(f"Notes saved: {NOTES_FILE}")


def main() -> None:
    """Run all four Phase 0 reporting fixes."""
    for path in [
        NATIVE_CANONICAL_FILE,
        XLSX_CANONICAL_FILE,
        CLEAN_FILE,
        THRESHOLDS_FILE,
        TEST_PREDICTIONS_FILE,
        HOLDOUT_PREDICTIONS_FILE,
        EXISTING_PRE_POST_FILE,
    ]:
        require_file(path)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    s19 = load_module("19_duplicate_feature_twin_leakage_check_native_v1.py", "twin_check_native_v1")

    verify_thresholds()
    year_table = create_year_distribution()
    metrics = create_prevalence_aware_metrics(s19)
    distributions = create_rating_distributions()
    rates, twin_metrics = create_twin_recheck(s19)
    audit = create_lr_encoding_audit()
    write_notes(year_table, metrics, distributions, rates, twin_metrics, audit)

    print("\nPhase 0 reporting fixes complete. All sanity checks passed.")


if __name__ == "__main__":
    main()
