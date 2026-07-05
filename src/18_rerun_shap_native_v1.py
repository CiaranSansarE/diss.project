"""Rerun SHAP explainability for native_v1 Model A HGB classifiers.

This script loads the saved native_v1 HistGradientBoostingClassifier pipelines.
It does not retrain Model A, build Model B, create the technical priority score,
or modify the native cleaned parquet. SHAP values explain the fitted prediction
function, not causal retrofit effects.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_HELPER_FILE = PROJECT_ROOT / "src" / "10_model_a_shap_v1.py"

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

THRESHOLDS_FILE = TABLES_DIR / "model_a_train_thresholds_native_v1.csv"
FEATURES_USED_FILE = TABLES_DIR / "model_a_features_used_native_v1.csv"
SCREENING_METRICS_FILE = TABLES_DIR / "model_a_screening_metrics_native_v1.csv"
CLASSIFICATION_METRICS_FILE = TABLES_DIR / "model_a_classification_metrics_native_v1.csv"
SCREENING_NOTES_FILE = NOTES_DIR / "model_a_screening_native_v1_notes.md"
OLD_XLSX_SHAP_FILE = TABLES_DIR / "model_a_shap_global_importance_v1.csv"

NOTES_FILE = NOTES_DIR / "model_a_shap_native_v1_notes.md"

GLOBAL_SHAP_FILE = TABLES_DIR / "model_a_shap_global_importance_native_v1.csv"
HOLDOUT_SHAP_FILE = TABLES_DIR / "model_a_shap_global_importance_2026_holdout_native_v1.csv"
COMPARISON_FILE = TABLES_DIR / "model_a_shap_ber_vs_co2_comparison_native_v1.csv"
PERMUTATION_FILE = TABLES_DIR / "model_a_permutation_importance_native_v1.csv"
FEATURE_RISK_FILE = TABLES_DIR / "model_a_feature_risk_summary_native_v1.csv"
TOP_RISK_PROFILE_FILE = TABLES_DIR / "model_a_top_risk_profile_native_v1.csv"
LOCAL_EXAMPLES_FILE = TABLES_DIR / "model_a_shap_local_examples_native_v1.csv"

RANDOM_STATE = 42
BACKGROUND_SAMPLE_SIZE = 1_000
TEST_SHAP_SAMPLE_SIZE = 5_000
HOLDOUT_SHAP_SAMPLE_SIZE = 3_000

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
        "model_path": MODEL_DIR / "model_a_hgb_high_ber_top_20_native_v1.joblib",
        "short_name": "high_ber_top20",
        "is_main": True,
    },
    {
        "model_target": "high_co2_top_20_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_co2_top_20_native_v1.joblib",
        "short_name": "high_co2_top20",
        "is_main": True,
    },
    {
        "model_target": "high_ber_top_10_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_ber_top_10_native_v1.joblib",
        "short_name": "high_ber_top10",
        "is_main": False,
    },
    {
        "model_target": "high_co2_top_10_percent",
        "model_path": MODEL_DIR / "model_a_hgb_high_co2_top_10_native_v1.joblib",
        "short_name": "high_co2_top10",
        "is_main": False,
    },
]

FIGURE_NAMES = {
    "shap_high_ber_top20": FIGURES_DIR / "model_a_shap_bar_high_ber_top20_native_v1.png",
    "shap_high_co2_top20": FIGURES_DIR / "model_a_shap_bar_high_co2_top20_native_v1.png",
    "perm_high_ber_top20": FIGURES_DIR / "model_a_permutation_importance_high_ber_top20_native_v1.png",
    "perm_high_co2_top20": FIGURES_DIR / "model_a_permutation_importance_high_co2_top20_native_v1.png",
    "risk_period_ber": FIGURES_DIR / "model_a_feature_risk_construction_period_high_ber_top20_native_v1.png",
    "risk_period_co2": FIGURES_DIR / "model_a_feature_risk_construction_period_high_co2_top20_native_v1.png",
    "risk_fuel_co2": FIGURES_DIR / "model_a_feature_risk_mainspaceheatingfuel_high_co2_top20_native_v1.png",
    "risk_dwelling_ber": FIGURES_DIR / "model_a_feature_risk_dwellingtype_high_ber_top20_native_v1.png",
    "risk_floor_ber": FIGURES_DIR / "model_a_feature_risk_floorarea_high_ber_top20_native_v1.png",
    "risk_floor_co2": FIGURES_DIR / "model_a_feature_risk_floorarea_high_co2_top20_native_v1.png",
}


def load_helper_module() -> Any:
    """Load the existing SHAP helper script despite its numeric filename."""
    spec = importlib.util.spec_from_file_location("model_a_shap_helpers", LEGACY_HELPER_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load helper module from {LEGACY_HELPER_FILE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configure_helper(helper: Any) -> None:
    """Patch helper constants so all work is native_v1 scoped."""
    helper.DATA_FILE = DATA_FILE
    helper.MODEL_DIR = MODEL_DIR
    helper.TABLES_DIR = TABLES_DIR
    helper.FIGURES_DIR = FIGURES_DIR
    helper.NOTES_DIR = NOTES_DIR
    helper.THRESHOLDS_FILE = THRESHOLDS_FILE
    helper.FEATURES_USED_FILE = FEATURES_USED_FILE
    helper.SCREENING_METRICS_FILE = SCREENING_METRICS_FILE
    helper.SCREENING_NOTES_FILE = SCREENING_NOTES_FILE
    helper.NOTES_FILE = NOTES_FILE
    helper.GLOBAL_SHAP_FILE = GLOBAL_SHAP_FILE
    helper.HOLDOUT_SHAP_FILE = HOLDOUT_SHAP_FILE
    helper.COMPARISON_FILE = COMPARISON_FILE
    helper.PERMUTATION_FILE = PERMUTATION_FILE
    helper.FEATURE_RISK_FILE = FEATURE_RISK_FILE
    helper.TOP_RISK_PROFILE_FILE = TOP_RISK_PROFILE_FILE
    helper.LOCAL_EXAMPLES_FILE = LOCAL_EXAMPLES_FILE
    helper.RANDOM_STATE = RANDOM_STATE
    helper.BACKGROUND_SAMPLE_SIZE = BACKGROUND_SAMPLE_SIZE
    helper.TEST_SHAP_SAMPLE_SIZE = TEST_SHAP_SAMPLE_SIZE
    helper.HOLDOUT_SHAP_SAMPLE_SIZE = HOLDOUT_SHAP_SAMPLE_SIZE
    helper.MAIN_FEATURES = MAIN_FEATURES
    helper.CATEGORICAL_FEATURES = CATEGORICAL_FEATURES
    helper.CONTINUOUS_TARGETS = CONTINUOUS_TARGETS
    helper.TARGET_TO_CONTINUOUS = TARGET_TO_CONTINUOUS
    helper.MODEL_SPECS = MODEL_SPECS
    helper.FIGURE_NAMES = FIGURE_NAMES


def require_inputs() -> None:
    """Validate required native inputs."""
    required = [
        DATA_FILE,
        THRESHOLDS_FILE,
        FEATURES_USED_FILE,
        SCREENING_METRICS_FILE,
        CLASSIFICATION_METRICS_FILE,
        SCREENING_NOTES_FILE,
        MODEL_DIR / "model_a_hgb_high_ber_top_20_native_v1.joblib",
        MODEL_DIR / "model_a_hgb_high_co2_top_20_native_v1.joblib",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required native SHAP inputs:\n" + "\n".join(missing))


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Safely coerce a column to numeric."""
    return pd.to_numeric(df[column], errors="coerce")


def load_modelling_view() -> pd.DataFrame:
    """Load native_v1 and reproduce the native Model A modelling view."""
    print(f"Loading native_v1 dataset: {DATA_FILE}")
    needed_columns = sorted(set(MAIN_FEATURES + CONTINUOUS_TARGETS + ["assessment_year", "construction_age"]))
    df = pd.read_parquet(DATA_FILE, columns=needed_columns).copy()
    df["row_id_original"] = df.index

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype("object").where(df[column].notna(), "Missing")
    for column in ["groundfloorarea_sq_m", "berrating", "co2rating", "assessment_year", "construction_age"]:
        df[column] = as_numeric(df, column)

    rows_before = len(df)
    df = df.loc[~(df["construction_age"] < 0)].copy()
    print(f"Excluded construction_age < 0 rows: {rows_before - len(df):,}")

    years = df["assessment_year"]
    df["split"] = np.select(
        [years <= 2023, years == 2024, years == 2025, years == 2026],
        ["train", "validation", "test", "sensitivity_holdout"],
        default="excluded",
    )
    excluded = int(df["split"].eq("excluded").sum())
    if excluded:
        print(f"Rows outside native Model A split rules ignored: {excluded:,}")
    df = df.loc[~df["split"].eq("excluded")].copy()
    print(f"Modelling rows after exclusions: {len(df):,}")
    return df


def add_target_labels(df: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    """Recreate Model A binary labels from native training thresholds."""
    df = df.copy()
    for target_name, continuous_target in TARGET_TO_CONTINUOUS.items():
        threshold = thresholds.loc[thresholds["target_name"].eq(target_name), "threshold_value"]
        if threshold.empty:
            raise ValueError(f"Missing native training threshold for {target_name}")
        df[target_name] = (df[continuous_target] >= float(threshold.iloc[0])).astype(int)
    return df


def sample_split(df: pd.DataFrame, split_name: str, n_rows: int) -> pd.DataFrame:
    """Sample a split reproducibly, using all rows if the split is smaller."""
    subset = df.loc[df["split"].eq(split_name)].copy()
    if len(subset) <= n_rows:
        return subset
    return subset.sample(n=n_rows, random_state=RANDOM_STATE)


def top_features_lines(global_shap_df: pd.DataFrame, model_target: str, n_rows: int = 5) -> list[str]:
    """Return top SHAP feature lines for notes and terminal output."""
    subset = global_shap_df.loc[
        global_shap_df["model_target"].eq(model_target)
        & global_shap_df["split_explained"].eq("test_2025")
    ].sort_values("rank")
    if subset.empty or subset["mean_abs_shap"].isna().all():
        return ["SHAP unavailable; use permutation importance fallback."]
    return [
        f"`{row['feature_name']}`: mean |SHAP| {row['mean_abs_shap']:.6f} (rank {int(row['rank'])})"
        for _, row in subset.head(n_rows).iterrows()
    ]


def format_bullets(lines: list[str]) -> str:
    """Format markdown bullets."""
    if not lines:
        return "- Not available"
    return "\n".join(f"- {line}" for line in lines)


def feature_risk_line(helper: Any, feature_risk_df: pd.DataFrame, model_target: str, feature_name: str) -> str:
    """Use helper text but strip its markdown bullet for composition."""
    return helper.feature_risk_text(feature_risk_df, model_target, feature_name).removeprefix("- ")


def profile_line(helper: Any, profile_df: pd.DataFrame, model_target: str) -> str:
    """Return the top-risk profile summary for one target."""
    return helper.top_risk_profile_text(profile_df, model_target)


def compare_with_old_xlsx(global_shap_df: pd.DataFrame) -> str:
    """Compare native SHAP rankings with old xlsx proof-of-process rankings if available."""
    if not OLD_XLSX_SHAP_FILE.exists():
        return "Previous xlsx SHAP output was not found, so no direct comparison is included."
    try:
        old = pd.read_csv(OLD_XLSX_SHAP_FILE)
        lines = []
        for target in ["high_ber_top_20_percent", "high_co2_top_20_percent"]:
            native_top = (
                global_shap_df.loc[
                    global_shap_df["model_target"].eq(target)
                    & global_shap_df["split_explained"].eq("test_2025")
                ]
                .sort_values("rank")
                .head(5)["feature_name"]
                .astype(str)
                .tolist()
            )
            old_top = (
                old.loc[old["model_target"].eq(target) & old["split_explained"].eq("test_2025")]
                .sort_values("rank")
                .head(5)["feature_name"]
                .astype(str)
                .tolist()
            )
            overlap = len(set(native_top).intersection(old_top))
            lines.append(f"`{target}`: top-five overlap with xlsx proof-of-process SHAP = {overlap}/5.")
        return "\n".join(f"- {line}" for line in lines)
    except Exception as exc:
        return f"Previous xlsx SHAP output was found but could not be compared cleanly: {exc}"


def shap_failure_lines(shap_results: list[Any]) -> list[str]:
    """Format SHAP failure/fallback status."""
    failures = [result for result in shap_results if not result.ok]
    if not failures:
        return ["None"]
    return [
        f"`{result.model_target}` on `{result.split_explained}`: {result.explainer_used}; "
        f"{str(result.error).splitlines()[0]}"
        for result in failures
    ]


def write_notes(
    helper: Any,
    df: pd.DataFrame,
    explained_models: list[str],
    shap_results: list[Any],
    global_shap_df: pd.DataFrame,
    feature_risk_df: pd.DataFrame,
    profile_df: pd.DataFrame,
) -> None:
    """Write native_v1 SHAP notes."""
    train_n = int(df["split"].eq("train").sum())
    test_n = int(df["split"].eq("test").sum())
    holdout_n = int(df["split"].eq("sensitivity_holdout").sum())
    top10_explained = [target for target in explained_models if "top_10" in target]
    top10_text = (
        "Top-10 sensitivity models were also explained: " + ", ".join(f"`{target}`" for target in top10_explained)
        if top10_explained
        else "Top-10 sensitivity models were not available or were not explained."
    )

    notes = f"""# Model A SHAP Native V1 Notes

## 1. Purpose

This reruns SHAP on the selected native_v1 Model A HGB classifiers after correcting the Excel truncation issue. The old xlsx-based SHAP outputs are proof-of-process only.

## 2. Models Explained

Main models:

- `high_ber_top_20_percent`
- `high_co2_top_20_percent`

{top10_text}

## 3. Data and Sample

- Dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Modelling rows after excluding `construction_age < 0`: {len(df):,}
- Training rows available for background sampling: {train_n:,}
- Main split explained: 2025 test set ({test_n:,} rows)
- SHAP background sample target: {BACKGROUND_SAMPLE_SIZE:,} rows
- SHAP 2025 test explanation sample target: {TEST_SHAP_SAMPLE_SIZE:,} rows
- 2026 holdout/sensitivity rows: {holdout_n:,}
- 2026 holdout SHAP sample target: {HOLDOUT_SHAP_SAMPLE_SIZE:,} rows

## 4. Feature Set

The six Model A features are:

{format_bullets([f'`{feature}`' for feature in MAIN_FEATURES])}

## 5. SHAP Method

Saved fitted native_v1 pipelines were loaded from `outputs/models/`. The fitted preprocessing step was applied consistently before explanation, so SHAP was calculated on the same transformed inputs used by the HGB estimator. The transformed inputs map one-to-one back to the six original Model A features. TreeExplainer was attempted first; if it failed, a general SHAP explainer was attempted. Permutation importance was also calculated on a 10,000-row 2025 test sample as a robustness check.

Categorical variables are ordinal encoded for the HGB model, so global SHAP importance rankings are safer than exact category-level marginal-effect claims.

## 6. Global Importance Findings

Top SHAP features for `high_ber_top_20_percent`:

{format_bullets(top_features_lines(global_shap_df, "high_ber_top_20_percent"))}

Top SHAP features for `high_co2_top_20_percent`:

{format_bullets(top_features_lines(global_shap_df, "high_co2_top_20_percent"))}

## 7. BER vs CO2 Comparison

The comparison table `outputs/tables/model_a_shap_ber_vs_co2_comparison_native_v1.csv` records similarities and differences between the BER and CO2 top-20 rankings.

## 8. Feature-Risk Patterns

Headline feature-risk patterns from the 2025 test split:

{format_bullets([
        feature_risk_line(helper, feature_risk_df, "high_ber_top_20_percent", "construction_period"),
        feature_risk_line(helper, feature_risk_df, "high_co2_top_20_percent", "construction_period"),
        feature_risk_line(helper, feature_risk_df, "high_co2_top_20_percent", "mainspaceheatingfuel"),
        feature_risk_line(helper, feature_risk_df, "high_ber_top_20_percent", "dwellingtypedescr"),
        feature_risk_line(helper, feature_risk_df, "high_ber_top_20_percent", "groundfloorarea_sq_m"),
        feature_risk_line(helper, feature_risk_df, "high_co2_top_20_percent", "groundfloorarea_sq_m"),
    ])}

## 9. Top-Risk Profiles

{profile_line(helper, profile_df, "high_ber_top_20_percent")}

{profile_line(helper, profile_df, "high_co2_top_20_percent")}

## 10. Interpretation Caution

SHAP explains the fitted model, not causal effects. BER and CO2 are modelled asset-performance outputs. The model does not predict actual household energy use or actual retrofit savings. Cost and equity are not included.

SHAP failures or fallbacks:

{format_bullets(shap_failure_lines(shap_results))}

## 11. Comparison With XLSX Proof-Of-Process SHAP

{compare_with_old_xlsx(global_shap_df)}

## 12. Next Step

After SHAP, run duplicate feature-twin leakage check and outlier sensitivity before creating the technical priority score.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_summary(global_shap_df: pd.DataFrame, explained_models: list[str], df: pd.DataFrame, holdout_completed: bool) -> None:
    """Print the requested terminal summary."""
    print("\nModel A SHAP native_v1 complete.")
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
    for line in top_features_lines(global_shap_df, "high_ber_top_20_percent"):
        print(f"- {line}")
    print("\nTop 5 SHAP features for high_co2_top_20_percent:")
    for line in top_features_lines(global_shap_df, "high_co2_top_20_percent"):
        print(f"- {line}")
    print(f"\n2026 holdout SHAP completed: {holdout_completed}")
    print(f"Notes path: {NOTES_FILE}")


def main() -> None:
    """Run the native_v1 SHAP workflow."""
    helper = load_helper_module()
    configure_helper(helper)
    helper.ensure_dirs()
    helper.check_dependencies()
    require_inputs()
    helper.validate_feature_set()

    thresholds = pd.read_csv(THRESHOLDS_FILE)
    df = add_target_labels(load_modelling_view(), thresholds)
    df_train = df.loc[df["split"].eq("train")].copy()
    df_test = df.loc[df["split"].eq("test")].copy()

    background = sample_split(df, "train", BACKGROUND_SAMPLE_SIZE)
    test_sample = sample_split(df, "test", TEST_SHAP_SAMPLE_SIZE)
    holdout_sample = sample_split(df, "sensitivity_holdout", HOLDOUT_SHAP_SAMPLE_SIZE)

    shap_results: list[Any] = []
    global_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    permutation_frames: list[pd.DataFrame] = []
    feature_risk_frames: list[pd.DataFrame] = []
    profile_frames: list[pd.DataFrame] = []
    local_frames: list[pd.DataFrame] = []
    explained_models: list[str] = []

    for spec in MODEL_SPECS:
        model = helper.load_model(spec)
        if model is None:
            continue

        model_target = spec["model_target"]
        short_name = spec["short_name"]
        explained_models.append(model_target)

        print(f"\nExplaining {model_target} with SHAP on 2025 test sample")
        test_result = helper.compute_shap_values(
            model,
            background[MAIN_FEATURES],
            test_sample[MAIN_FEATURES],
            model_target,
            "test_2025",
        )
        shap_results.append(test_result)
        global_rows.extend(helper.shap_importance_rows(test_result))

        print(f"Explaining {model_target} with SHAP on 2026 holdout sample")
        holdout_result = helper.compute_shap_values(
            model,
            background[MAIN_FEATURES],
            holdout_sample[MAIN_FEATURES],
            model_target,
            "sensitivity_holdout_2026",
        )
        shap_results.append(holdout_result)
        holdout_rows.extend(helper.shap_importance_rows(holdout_result))

        if spec["is_main"]:
            permutation_frames.append(helper.run_permutation_importance(model, df_test, model_target, short_name))
            feature_risk_frames.append(helper.create_feature_risk_summary(model, df_test, model_target, short_name))
            profile_frames.append(helper.create_top_risk_profile(model, df_test, model_target, short_name))
            local_frames.append(helper.create_local_examples(model, df_train, df_test, model_target, short_name))

    global_shap_df = pd.DataFrame(global_rows)
    holdout_shap_df = pd.DataFrame(holdout_rows)
    permutation_df = pd.concat(permutation_frames, ignore_index=True) if permutation_frames else pd.DataFrame()
    feature_risk_df = pd.concat(feature_risk_frames, ignore_index=True) if feature_risk_frames else pd.DataFrame()
    profile_df = pd.concat(profile_frames, ignore_index=True) if profile_frames else pd.DataFrame()
    local_df = pd.concat(local_frames, ignore_index=True) if local_frames else pd.DataFrame()
    comparison_df = helper.make_shap_comparison(global_shap_df)

    global_shap_df.to_csv(GLOBAL_SHAP_FILE, index=False)
    holdout_shap_df.to_csv(HOLDOUT_SHAP_FILE, index=False)
    comparison_df.to_csv(COMPARISON_FILE, index=False)
    permutation_df.to_csv(PERMUTATION_FILE, index=False)
    feature_risk_df.to_csv(FEATURE_RISK_FILE, index=False)
    profile_df.to_csv(TOP_RISK_PROFILE_FILE, index=False)
    local_df.to_csv(LOCAL_EXAMPLES_FILE, index=False)

    helper.create_figures(global_shap_df, permutation_df, feature_risk_df)
    write_notes(helper, df, explained_models, shap_results, global_shap_df, feature_risk_df, profile_df)
    holdout_completed = any(
        result.ok and result.split_explained == "sensitivity_holdout_2026" for result in shap_results
    )
    print_summary(global_shap_df, explained_models, df, holdout_completed)


if __name__ == "__main__":
    main()
