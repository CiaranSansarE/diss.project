"""Finalize Model A design after EDA v2.

This script is a design and validation step for the restricted low-information
screening model. It writes Model A feature, target, temporal split, construction
age quality, readiness, and notes outputs.

No models are trained, SHAP is not run, and the cleaned v2 dataset is not
modified.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
MODEL_A_INITIAL_WHITELIST = PROJECT_ROOT / "outputs" / "tables" / "model_a_restricted_feature_whitelist_v1.csv"
EDA_NUMERIC_SUMMARY = PROJECT_ROOT / "outputs" / "tables" / "eda_numeric_summary_v2.csv"
EDA_CONSTRUCTION_PERIOD = PROJECT_ROOT / "outputs" / "tables" / "eda_by_construction_period_v2.csv"
EDA_MAIN_HEATING_FUEL = PROJECT_ROOT / "outputs" / "tables" / "eda_by_mainspaceheatingfuel_v2.csv"
EDA_TEMPORAL_SPLIT = PROJECT_ROOT / "outputs" / "tables" / "eda_temporal_split_counts_option_b_v2.csv"
EDA_NOTES = PROJECT_ROOT / "reports" / "notes" / "eda_v2_notes.md"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

OUTPUTS = {
    "final_feature_whitelist": TABLES_DIR / "model_a_final_feature_whitelist_v1.csv",
    "target_strategy": TABLES_DIR / "model_a_target_strategy_v1.csv",
    "temporal_split": TABLES_DIR / "model_a_temporal_split_final_v1.csv",
    "construction_age_quality": TABLES_DIR / "model_a_construction_age_quality_check_v1.csv",
    "readiness": TABLES_DIR / "model_a_modelling_readiness_check_v1.csv",
    "notes": NOTES_DIR / "model_a_design_v1.md",
}

MAIN_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "ventilationmethod",
]

SENSITIVITY_FEATURES = [
    "year_of_construction",
    "construction_age",
    "floor_area_band",
    "assessment_year",
    "purposeofrating",
]

EXCLUDED_MODEL_A_FEATURES = [
    "energyrating",
    "berrating",
    "co2rating",
    "epc",
    "cpc",
    "totalprimaryenergyfact",
    "totalco2emissions",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
]

HIGH_LEAKAGE_PREDICTOR_BLOCKLIST = {
    "energyrating",
    "berrating",
    "co2rating",
    "epc",
    "cpc",
    "totalprimaryenergyfact",
    "totalco2emissions",
}

CONTINUOUS_TARGETS = ["berrating", "co2rating"]


def ensure_dirs() -> None:
    """Create output directories if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def require_file(path: Path) -> None:
    """Raise a clear error if a required input is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def percent(numerator: float, denominator: float) -> float:
    """Return a percentage rounded to six decimals."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric series, or an all-missing series if absent."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def as_bool(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a Boolean series, or False if the column is absent."""
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].fillna(False).astype(bool)


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """Save a CSV without an index."""
    df.to_csv(path, index=False)


def infer_feature_type(df: pd.DataFrame, feature: str, fallback: str = "unknown") -> str:
    """Infer a simple feature type."""
    if feature not in df.columns:
        return fallback
    if feature.startswith("flag_") or str(df[feature].dtype) == "bool":
        return "flag"
    if feature in {"assessment_year", "year_of_construction", "construction_age"}:
        return "numeric"
    if pd.api.types.is_numeric_dtype(df[feature]):
        return "numeric"
    return "categorical"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load the cleaned dataset and design-supporting EDA artefacts."""
    for path in [
        DATA_FILE,
        MODEL_A_INITIAL_WHITELIST,
        EDA_NUMERIC_SUMMARY,
        EDA_CONSTRUCTION_PERIOD,
        EDA_MAIN_HEATING_FUEL,
        EDA_TEMPORAL_SPLIT,
        EDA_NOTES,
    ]:
        require_file(path)

    print(f"Loading cleaned v2 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    print(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")

    initial_whitelist = pd.read_csv(MODEL_A_INITIAL_WHITELIST)
    numeric_summary = pd.read_csv(EDA_NUMERIC_SUMMARY)
    construction_period = pd.read_csv(EDA_CONSTRUCTION_PERIOD)
    heating_fuel = pd.read_csv(EDA_MAIN_HEATING_FUEL)
    temporal_split = pd.read_csv(EDA_TEMPORAL_SPLIT)
    eda_notes = EDA_NOTES.read_text(encoding="utf-8", errors="replace")
    return df, initial_whitelist, numeric_summary, construction_period, heating_fuel, temporal_split, eda_notes


def create_construction_age_quality_check(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Check negative and missing construction_age values."""
    age = as_numeric(df, "construction_age")
    negative_mask = age < 0
    missing_mask = age.isna()
    negative_count = int(negative_mask.sum())
    missing_count = int(missing_mask.sum())

    rows: list[dict[str, Any]] = [
        {
            "section": "overall_metric",
            "metric": "construction_age_negative_count",
            "value": negative_count,
            "assessment_year": np.nan,
            "year_of_construction": np.nan,
            "construction_age": np.nan,
            "row_count": negative_count,
            "percent_of_dataset": percent(negative_count, len(df)),
            "countyname": "",
            "dwellingtypedescr": "",
            "berrating": np.nan,
            "co2rating": np.nan,
            "note": "Records where construction_age < 0.",
        },
        {
            "section": "overall_metric",
            "metric": "construction_age_missing_count",
            "value": missing_count,
            "assessment_year": np.nan,
            "year_of_construction": np.nan,
            "construction_age": np.nan,
            "row_count": missing_count,
            "percent_of_dataset": percent(missing_count, len(df)),
            "countyname": "",
            "dwellingtypedescr": "",
            "berrating": np.nan,
            "co2rating": np.nan,
            "note": "Records where construction_age is missing.",
        },
        {
            "section": "overall_metric",
            "metric": "construction_age_min",
            "value": age.min(),
            "assessment_year": np.nan,
            "year_of_construction": np.nan,
            "construction_age": np.nan,
            "row_count": np.nan,
            "percent_of_dataset": np.nan,
            "countyname": "",
            "dwellingtypedescr": "",
            "berrating": np.nan,
            "co2rating": np.nan,
            "note": "Minimum construction_age in cleaned v2.",
        },
    ]

    if negative_count > 0:
        negative_df = df.loc[negative_mask].copy()

        by_assessment = negative_df.groupby("assessment_year", dropna=False).size().reset_index(name="row_count")
        for _, row in by_assessment.sort_values("assessment_year").iterrows():
            rows.append(
                {
                    "section": "negative_by_assessment_year",
                    "metric": "row_count",
                    "value": row["row_count"],
                    "assessment_year": row["assessment_year"],
                    "year_of_construction": np.nan,
                    "construction_age": np.nan,
                    "row_count": row["row_count"],
                    "percent_of_dataset": percent(row["row_count"], len(df)),
                    "countyname": "",
                    "dwellingtypedescr": "",
                    "berrating": np.nan,
                    "co2rating": np.nan,
                    "note": "Negative construction_age records by assessment_year.",
                }
            )

        by_construction = negative_df.groupby("year_of_construction", dropna=False).size().reset_index(name="row_count")
        for _, row in by_construction.sort_values("year_of_construction").iterrows():
            rows.append(
                {
                    "section": "negative_by_year_of_construction",
                    "metric": "row_count",
                    "value": row["row_count"],
                    "assessment_year": np.nan,
                    "year_of_construction": row["year_of_construction"],
                    "construction_age": np.nan,
                    "row_count": row["row_count"],
                    "percent_of_dataset": percent(row["row_count"], len(df)),
                    "countyname": "",
                    "dwellingtypedescr": "",
                    "berrating": np.nan,
                    "co2rating": np.nan,
                    "note": "Negative construction_age records by year_of_construction.",
                }
            )

        by_both = (
            negative_df.groupby(["assessment_year", "year_of_construction"], dropna=False)
            .size()
            .reset_index(name="row_count")
        )
        for _, row in by_both.sort_values(["assessment_year", "year_of_construction"]).iterrows():
            rows.append(
                {
                    "section": "negative_by_assessment_and_construction_year",
                    "metric": "row_count",
                    "value": row["row_count"],
                    "assessment_year": row["assessment_year"],
                    "year_of_construction": row["year_of_construction"],
                    "construction_age": np.nan,
                    "row_count": row["row_count"],
                    "percent_of_dataset": percent(row["row_count"], len(df)),
                    "countyname": "",
                    "dwellingtypedescr": "",
                    "berrating": np.nan,
                    "co2rating": np.nan,
                    "note": "Negative construction_age records grouped by assessment_year and year_of_construction.",
                }
            )

        example_columns = [
            "countyname",
            "dwellingtypedescr",
            "assessment_year",
            "year_of_construction",
            "construction_age",
            "berrating",
            "co2rating",
        ]
        for _, row in negative_df[example_columns].head(50).iterrows():
            rows.append(
                {
                    "section": "negative_examples",
                    "metric": "example",
                    "value": np.nan,
                    "assessment_year": row.get("assessment_year", np.nan),
                    "year_of_construction": row.get("year_of_construction", np.nan),
                    "construction_age": row.get("construction_age", np.nan),
                    "row_count": np.nan,
                    "percent_of_dataset": np.nan,
                    "countyname": row.get("countyname", ""),
                    "dwellingtypedescr": row.get("dwellingtypedescr", ""),
                    "berrating": row.get("berrating", np.nan),
                    "co2rating": row.get("co2rating", np.nan),
                    "note": "Example record with construction_age < 0.",
                }
            )

    quality = pd.DataFrame(rows)
    save_csv(quality, OUTPUTS["construction_age_quality"])
    return quality, negative_count, missing_count


def create_final_feature_whitelist(df: pd.DataFrame, initial_whitelist: pd.DataFrame) -> pd.DataFrame:
    """Create the final Model A main/sensitivity/excluded feature table."""
    initial_lookup = initial_whitelist.set_index("feature_name").to_dict(orient="index")

    rows: list[dict[str, Any]] = []
    for feature in MAIN_FEATURES:
        rows.append(
            {
                "feature_name": feature,
                "role": "main",
                "feature_type": initial_lookup.get(feature, {}).get("feature_type", infer_feature_type(df, feature)),
                "leakage_risk": initial_lookup.get(feature, {}).get("leakage_risk", "needs_review"),
                "reason": "Low-information feature retained in the main restricted screening model.",
                "dissertation_note": "Main Model A predictor; selected to support transparent technical screening without BER output leakage.",
            }
        )

    sensitivity_reasons = {
        "year_of_construction": "Sensitivity-only because construction_period is the main age proxy and avoids redundant age encoding.",
        "construction_age": "Sensitivity-only because construction_period is the main age proxy and construction_age can create temporal redundancy.",
        "floor_area_band": "Sensitivity-only because groundfloorarea_sq_m is the main floor-area feature.",
        "assessment_year": "Sensitivity-only because it may capture assessment timing and policy/process changes rather than dwelling characteristics.",
        "purposeofrating": "Sensitivity-only because assessment context may introduce selection effects.",
    }
    for feature in SENSITIVITY_FEATURES:
        rows.append(
            {
                "feature_name": feature,
                "role": "sensitivity",
                "feature_type": initial_lookup.get(feature, {}).get("feature_type", infer_feature_type(df, feature)),
                "leakage_risk": initial_lookup.get(feature, {}).get("leakage_risk", "needs_review"),
                "reason": sensitivity_reasons[feature],
                "dissertation_note": "Available for sensitivity checks, not for the primary Model A specification.",
            }
        )

    for feature in EXCLUDED_MODEL_A_FEATURES:
        if feature not in df.columns:
            continue
        leakage_risk = "high" if feature in HIGH_LEAKAGE_PREDICTOR_BLOCKLIST else "medium"
        reason = (
            "Excluded because it is a target or direct BER/DEAP output component."
            if feature in HIGH_LEAKAGE_PREDICTOR_BLOCKLIST
            else "Excluded from Model A because it is a detailed BER technical input, not a low-information feature."
        )
        rows.append(
            {
                "feature_name": feature,
                "role": "excluded",
                "feature_type": infer_feature_type(df, feature),
                "leakage_risk": leakage_risk,
                "reason": reason,
                "dissertation_note": "Do not use as a Model A predictor.",
            }
        )

    whitelist = pd.DataFrame(rows)
    save_csv(whitelist, OUTPUTS["final_feature_whitelist"])
    return whitelist


def create_target_strategy() -> pd.DataFrame:
    """Define continuous and future ranking/binary targets without altering the dataset."""
    rows = [
        {
            "target_name": "berrating",
            "target_type": "continuous_regression_target",
            "purpose": "Modelled BER/DEAP asset-performance energy outcome.",
            "evaluation_metrics": "MAE; RMSE; R2 as secondary; ranking lift and top-risk recall for screening interpretation.",
            "dissertation_note": "Use as a continuous target and as the basis for high-BER ranking targets.",
        },
        {
            "target_name": "co2rating",
            "target_type": "continuous_regression_target",
            "purpose": "Modelled BER/DEAP asset-performance CO2 outcome.",
            "evaluation_metrics": "MAE; RMSE; R2 as secondary; ranking lift and top-risk recall for screening interpretation.",
            "dissertation_note": "Use as a continuous target and as the basis for high-CO2 ranking targets.",
        },
        {
            "target_name": "high_ber_top_10_percent",
            "target_type": "future_binary_or_ranking_target",
            "purpose": "Identify dwellings in the highest decile of modelled BER energy demand.",
            "evaluation_metrics": "Top-decile recall; precision in top-risk decile; lift versus random targeting.",
            "dissertation_note": "Define during modelling from training data thresholds only; do not create in cleaned v2 yet.",
        },
        {
            "target_name": "high_ber_top_20_percent",
            "target_type": "future_binary_or_ranking_target",
            "purpose": "Identify dwellings in the highest quintile of modelled BER energy demand.",
            "evaluation_metrics": "Top-quintile recall; precision; lift versus random targeting.",
            "dissertation_note": "Define during modelling from training data thresholds only; do not create in cleaned v2 yet.",
        },
        {
            "target_name": "high_co2_top_10_percent",
            "target_type": "future_binary_or_ranking_target",
            "purpose": "Identify dwellings in the highest decile of modelled BER CO2 rating.",
            "evaluation_metrics": "Top-decile recall; precision in top-risk decile; lift versus random targeting.",
            "dissertation_note": "Define during modelling from training data thresholds only; do not create in cleaned v2 yet.",
        },
        {
            "target_name": "high_co2_top_20_percent",
            "target_type": "future_binary_or_ranking_target",
            "purpose": "Identify dwellings in the highest quintile of modelled BER CO2 rating.",
            "evaluation_metrics": "Top-quintile recall; precision; lift versus random targeting.",
            "dissertation_note": "Define during modelling from training data thresholds only; do not create in cleaned v2 yet.",
        },
    ]
    target_strategy = pd.DataFrame(rows)
    save_csv(target_strategy, OUTPUTS["target_strategy"])
    return target_strategy


def create_temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    """Confirm temporal split Option B for Model A."""
    years = as_numeric(df, "assessment_year")
    scale_flag = as_bool(df, "flag_after_ber_scale_change")
    split_masks = {
        "train": years <= 2023,
        "validation": years == 2024,
        "test": years == 2025,
        "sensitivity_holdout": years == 2026,
    }
    split_rules = {
        "train": "assessment_year <= 2023",
        "validation": "assessment_year == 2024",
        "test": "assessment_year == 2025",
        "sensitivity_holdout": "assessment_year == 2026",
    }

    rows: list[dict[str, Any]] = []
    for split_name, mask in split_masks.items():
        mask = mask.fillna(False)
        split_df = df.loc[mask]
        scale_count = int(scale_flag.loc[mask].sum())
        rows.append(
            {
                "split_name": split_name,
                "rule": split_rules[split_name],
                "row_count": len(split_df),
                "percent_of_dataset": percent(len(split_df), len(df)),
                "min_assessment_year": as_numeric(split_df, "assessment_year").min() if len(split_df) else np.nan,
                "max_assessment_year": as_numeric(split_df, "assessment_year").max() if len(split_df) else np.nan,
                "mean_berrating": as_numeric(split_df, "berrating").mean() if len(split_df) else np.nan,
                "median_berrating": as_numeric(split_df, "berrating").median() if len(split_df) else np.nan,
                "mean_co2rating": as_numeric(split_df, "co2rating").mean() if len(split_df) else np.nan,
                "median_co2rating": as_numeric(split_df, "co2rating").median() if len(split_df) else np.nan,
                "flag_after_ber_scale_change_count": scale_count,
                "flag_after_ber_scale_change_percent": percent(scale_count, len(split_df)),
            }
        )

    split = pd.DataFrame(rows)
    save_csv(split, OUTPUTS["temporal_split"])
    return split


def create_readiness_check(
    df: pd.DataFrame,
    final_whitelist: pd.DataFrame,
    temporal_split: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """Create Model A modelling readiness checks."""
    rows: list[dict[str, Any]] = []
    main_features = final_whitelist.loc[final_whitelist["role"].eq("main"), "feature_name"].tolist()
    sensitivity_features = final_whitelist.loc[final_whitelist["role"].eq("sensitivity"), "feature_name"].tolist()
    categorical_main = [
        feature
        for feature in main_features
        if feature in df.columns and not pd.api.types.is_numeric_dtype(df[feature])
    ]

    missing_main = [feature for feature in main_features if feature not in df.columns]
    rows.append(
        {
            "check_name": "all_main_model_a_features_exist",
            "status": "pass" if not missing_main else "fail",
            "value": len(main_features) - len(missing_main),
            "detail": "Missing: " + ", ".join(missing_main) if missing_main else "All main Model A features exist.",
        }
    )

    for feature in main_features:
        if feature not in df.columns:
            rows.append(
                {
                    "check_name": f"missingness_{feature}",
                    "status": "fail",
                    "value": np.nan,
                    "detail": "Feature is absent from cleaned v2.",
                }
            )
            continue
        missing_count = int(df[feature].isna().sum())
        rows.append(
            {
                "check_name": f"missingness_{feature}",
                "status": "pass" if percent(missing_count, len(df)) <= 5 else "warning",
                "value": missing_count,
                "detail": f"{percent(missing_count, len(df))}% missing.",
            }
        )

    for feature in categorical_main:
        unique_count = int(df[feature].nunique(dropna=True))
        status = "pass" if unique_count <= 100 else "warning"
        rows.append(
            {
                "check_name": f"cardinality_{feature}",
                "status": status,
                "value": unique_count,
                "detail": "Categorical cardinality for main Model A feature.",
            }
        )

    missing_targets = [target for target in CONTINUOUS_TARGETS if target not in df.columns]
    rows.append(
        {
            "check_name": "continuous_targets_exist",
            "status": "pass" if not missing_targets else "fail",
            "value": len(CONTINUOUS_TARGETS) - len(missing_targets),
            "detail": "Missing: " + ", ".join(missing_targets) if missing_targets else "berrating and co2rating exist.",
        }
    )

    high_leakage_in_predictors = sorted(set(main_features + sensitivity_features) & HIGH_LEAKAGE_PREDICTOR_BLOCKLIST)
    rows.append(
        {
            "check_name": "no_high_leakage_variables_in_predictors",
            "status": "pass" if not high_leakage_in_predictors else "fail",
            "value": len(high_leakage_in_predictors),
            "detail": "Found: " + ", ".join(high_leakage_in_predictors) if high_leakage_in_predictors else "No high-leakage variables in Model A main/sensitivity predictors.",
        }
    )

    test_row = temporal_split.loc[temporal_split["split_name"].eq("test")]
    test_has_2026 = False
    if not test_row.empty:
        max_year = test_row["max_assessment_year"].iloc[0]
        test_has_2026 = bool(pd.notna(max_year) and int(max_year) >= 2026)
    rows.append(
        {
            "check_name": "year_2026_not_in_main_test_set",
            "status": "pass" if not test_has_2026 else "fail",
            "value": 0 if not test_has_2026 else 1,
            "detail": "Option B uses 2025 as test and 2026 as sensitivity_holdout." if not test_has_2026 else "2026 appears in the main test set.",
        }
    )

    readiness = pd.DataFrame(rows)
    overall_status = "ready_with_cautions"
    if (readiness["status"] == "fail").any():
        overall_status = "not_ready"
    elif not (readiness["status"] == "warning").any():
        overall_status = "ready"

    readiness = pd.concat(
        [
            readiness,
            pd.DataFrame(
                [
                    {
                        "check_name": "overall_model_a_readiness_status",
                        "status": overall_status,
                        "value": np.nan,
                        "detail": "Ready means all required checks pass; cautions may still need modelling-stage handling.",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    save_csv(readiness, OUTPUTS["readiness"])
    return readiness, overall_status


def bullets(items: list[str]) -> str:
    """Format markdown bullets."""
    if not items:
        return "- None"
    return "\n".join(f"- `{item}`" for item in items)


def split_bullets(split: pd.DataFrame) -> str:
    """Format temporal split rows for notes."""
    return "\n".join(
        f"- {row['split_name']}: {int(row['row_count']):,} rows ({row['percent_of_dataset']:.2f}%), {row['rule']}"
        for _, row in split.iterrows()
    )


def write_notes(
    df: pd.DataFrame,
    final_whitelist: pd.DataFrame,
    target_strategy: pd.DataFrame,
    temporal_split: pd.DataFrame,
    construction_negative_count: int,
    construction_missing_count: int,
    readiness_status: str,
) -> None:
    """Write the Model A design notes."""
    main_features = final_whitelist.loc[final_whitelist["role"].eq("main"), "feature_name"].tolist()
    sensitivity_features = final_whitelist.loc[final_whitelist["role"].eq("sensitivity"), "feature_name"].tolist()
    continuous_targets = target_strategy.loc[
        target_strategy["target_type"].eq("continuous_regression_target"), "target_name"
    ].tolist()
    ranking_targets = target_strategy.loc[
        target_strategy["target_type"].eq("future_binary_or_ranking_target"), "target_name"
    ].tolist()

    notes = f"""# Model A Design V1

## Dataset used

Model A design uses `data/processed/ber_clean_existing_v2.parquet`.

- Rows: {len(df):,}
- Columns: {len(df.columns):,}

## Why Model A exists

Model A is the restricted low-information screening model for the focused MSc dissertation. It tests whether readily observable BER features can screen for dwellings with high modelled BER/DEAP energy demand and CO2 ratings.

The model does not predict actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

## Why the feature set is restricted

The main feature set avoids detailed BER technical inputs and direct BER/DEAP outputs. This keeps Model A aligned with a practical screening question: can low-information dwelling characteristics identify high modelled technical priority cases?

The main model also avoids redundant encodings. It does not use `construction_period`, `year_of_construction`, and `construction_age` together, and it does not use both `groundfloorarea_sq_m` and `floor_area_band` together.

## Why this avoids target leakage

`berrating` and `co2rating` are modelled BER/DEAP outputs. Variables such as `energyrating`, `epc`, `cpc`, delivered-energy components, primary-energy components, CO2 components, U-values, and system efficiencies are excluded from the main Model A predictor set because they either are targets/outputs or detailed technical inputs close to the BER calculation.

## Why old-home findings are intuitive but useful

EDA showed that older construction periods have higher mean modelled BER and CO2 ratings. This is intuitive, but it is still useful mechanism validation: it confirms the cleaned dataset reflects expected building-stock patterns before modelling, and it helps justify construction period as a transparent low-information feature.

## Final main feature set

{bullets(main_features)}

## Sensitivity features

{bullets(sensitivity_features)}

Sensitivity features are available for robustness checks but are not part of the primary Model A specification.

## Target strategy

Main continuous targets:

{bullets(continuous_targets)}

Future binary/ranking targets:

{bullets(ranking_targets)}

Binary/ranking targets should be created during modelling using training-data thresholds only. They are not added to the cleaned v2 dataset in this design step.

## Temporal split

Model A uses temporal split Option B:

{split_bullets(temporal_split)}

The 2026 records are kept as a sensitivity holdout because they contain all post-24 May 2026 BER display-scale-change records.

## Success criteria

Model A is not judged primarily by matching the full BER technical model's R2. Its purpose is to test whether low-information features can screen for high-priority technical cases.

Primary future metrics:

- top-decile recall for highest `berrating`
- top-quintile recall for highest `berrating`
- top-decile recall for highest `co2rating`
- top-quintile recall for highest `co2rating`
- precision in top-risk decile
- lift versus random targeting
- ROC-AUC for top-quartile high-energy classification
- ROC-AUC for top-quartile high-CO2 classification

Secondary metrics:

- MAE
- RMSE
- R2

## Construction age quality check

- `construction_age < 0` records: {construction_negative_count:,}
- Missing `construction_age` records: {construction_missing_count:,}

Negative construction ages appear where the recorded year of construction is after the assessment year. These records are documented in `outputs/tables/model_a_construction_age_quality_check_v1.csv`.

Because `construction_age` is sensitivity-only, these cases do not block the primary Model A specification. They should be handled carefully if the sensitivity model uses `construction_age`.

## Modelling readiness

Overall readiness status: **{readiness_status}**

Readiness details are saved to `outputs/tables/model_a_modelling_readiness_check_v1.csv`.

## Next step

The next step is to train Model A baseline and tree-based screening models. The first modelling script should create transparent baseline models and tree-based candidates, evaluate top-risk screening performance, and keep SHAP for the following explainability step.
"""
    OUTPUTS["notes"].write_text(notes, encoding="utf-8")


def main() -> None:
    """Run the post-EDA Model A design workflow."""
    ensure_dirs()
    (
        df,
        initial_whitelist,
        _numeric_summary,
        _construction_period,
        _heating_fuel,
        _eda_temporal_split,
        _eda_notes,
    ) = load_inputs()

    construction_quality, construction_negative_count, construction_missing_count = create_construction_age_quality_check(df)
    final_whitelist = create_final_feature_whitelist(df, initial_whitelist)
    target_strategy = create_target_strategy()
    temporal_split = create_temporal_split(df)
    readiness, readiness_status = create_readiness_check(df, final_whitelist, temporal_split)
    write_notes(
        df=df,
        final_whitelist=final_whitelist,
        target_strategy=target_strategy,
        temporal_split=temporal_split,
        construction_negative_count=construction_negative_count,
        construction_missing_count=construction_missing_count,
        readiness_status=readiness_status,
    )

    main_features = final_whitelist.loc[final_whitelist["role"].eq("main"), "feature_name"].tolist()
    sensitivity_features = final_whitelist.loc[final_whitelist["role"].eq("sensitivity"), "feature_name"].tolist()

    print("\nModel A design complete.")
    print("Main Model A features:")
    for feature in main_features:
        print(f"- {feature}")
    print("\nSensitivity features:")
    for feature in sensitivity_features:
        print(f"- {feature}")
    print("\nTemporal split counts:")
    for _, row in temporal_split.iterrows():
        print(f"- {row['split_name']}: {int(row['row_count']):,} rows")
    print(f"\nconstruction_age negative count: {construction_negative_count:,}")
    print(f"Readiness status: {readiness_status}")
    print(f"Notes file: {OUTPUTS['notes']}")


if __name__ == "__main__":
    main()
