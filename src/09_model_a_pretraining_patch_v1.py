"""Pre-training patch for Model A.

This script applies final validation/documentation patches before Model A
training. It does not train models, run SHAP, or modify the raw, canonical, or
cleaned v2 datasets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"
DATA_SOURCE_LOG = NOTES_DIR / "data_source_log.md"
DATA_SOURCE_OLD_DIR = NOTES_DIR / "data_source_log_old_directory"

OUTPUTS = {
    "feature_whitelist_v2": TABLES_DIR / "model_a_final_feature_whitelist_v2.csv",
    "dwelling_type_stability": TABLES_DIR / "pretraining_dwelling_type_stability_check_v1.csv",
    "negative_age_check": TABLES_DIR / "pretraining_negative_construction_age_check_v1.csv",
    "negative_age_examples": TABLES_DIR / "pretraining_negative_construction_age_examples_v1.csv",
    "modelling_view_policy": TABLES_DIR / "model_a_modelling_view_policy_v1.csv",
    "target_hierarchy": TABLES_DIR / "model_a_target_hierarchy_v1.csv",
    "model_b_note": NOTES_DIR / "model_b_lightweight_benchmark_note.md",
}

MAIN_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]

SENSITIVITY_FEATURES = [
    "ventilationmethod",
    "year_of_construction",
    "construction_age",
    "floor_area_band",
    "assessment_year",
    "purposeofrating",
]

EXCLUDED_FEATURES = [
    "energyrating",
    "berrating",
    "co2rating",
    "epc",
    "cpc",
    "totalprimaryenergyfact",
    "totalco2emissions",
    "deliveredlightingenergy",
    "deliveredenergypumpsfans",
    "deliveredenergymainwater",
    "deliveredenergymainspace",
    "primaryenergylighting",
    "primaryenergypumpsfans",
    "primaryenergymainwater",
    "primaryenergymainspace",
    "co2lighting",
    "co2pumpsfans",
    "co2mainwater",
    "co2mainspace",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
]

HIGH_LEAKAGE_FEATURES = {
    "energyrating",
    "berrating",
    "co2rating",
    "epc",
    "cpc",
    "totalprimaryenergyfact",
    "totalco2emissions",
    "deliveredlightingenergy",
    "deliveredenergypumpsfans",
    "deliveredenergymainwater",
    "deliveredenergymainspace",
    "primaryenergylighting",
    "primaryenergypumpsfans",
    "primaryenergymainwater",
    "primaryenergymainspace",
    "co2lighting",
    "co2pumpsfans",
    "co2mainwater",
    "co2mainspace",
}

GENERIC_OR_SURPRISING_DWELLING_TYPES = {"Basement Dwelling", "Apartment", "House"}

DATA_SOURCE_LOG_TEXT = """# Data Source Log

Dataset name: SEAI BER Research Tool / National BER Dataset  
Source URL: https://ndber.seai.ie/BERResearchTool/  
Raw file name: BERPublicsearch (DATASET).xlsx  
Raw file path: data/raw/BERPublicsearch (DATASET).xlsx  
Download date: 05/06/2026  
Workbook sheet: BERPublicsearch  
Raw data rows: 1,048,575  
Raw columns: 211  
Raw file size: 883,700,584 bytes / 842.8 MiB  
Canonical parquet: data/interim/ber_canonical_all_columns.parquet  
Cleaned working dataset: data/processed/ber_clean_existing_v2.parquet  

Notes:

- Raw Excel file is preserved unchanged.
- Canonical parquet preserves all 211 original SEAI columns plus helper fields.
- Cleaned v2 is the main working dataset.
- The BER dataset is updated over time, so the download date is important for reproducibility.
"""


def ensure_dirs() -> None:
    """Create output directories if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def percent(numerator: float, denominator: float) -> float:
    """Return a rounded percentage."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric series, or an all-missing series if absent."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def infer_feature_type(df: pd.DataFrame, feature: str) -> str:
    """Infer a simple feature type."""
    if feature not in df.columns:
        return "missing"
    if feature.startswith("flag_") or str(df[feature].dtype) == "bool":
        return "flag"
    if pd.api.types.is_numeric_dtype(df[feature]):
        return "numeric"
    return "categorical"


def safe_old_directory_destination() -> Path:
    """Find a safe old-directory destination if the requested one exists."""
    if not DATA_SOURCE_OLD_DIR.exists():
        return DATA_SOURCE_OLD_DIR
    suffix = 2
    while True:
        candidate = NOTES_DIR / f"data_source_log_old_directory_{suffix}"
        if not candidate.exists():
            return candidate
        suffix += 1


def fix_data_source_log() -> str:
    """Ensure data_source_log.md is a proper markdown file."""
    if DATA_SOURCE_LOG.exists() and DATA_SOURCE_LOG.is_dir():
        destination = safe_old_directory_destination()
        DATA_SOURCE_LOG.rename(destination)
        status = f"directory_renamed_to_{destination.name}"
    elif DATA_SOURCE_LOG.exists() and DATA_SOURCE_LOG.is_file():
        status = "file_updated"
    else:
        status = "file_created"

    DATA_SOURCE_LOG.write_text(DATA_SOURCE_LOG_TEXT, encoding="utf-8")
    return status


def load_dataset() -> pd.DataFrame:
    """Load the cleaned v2 dataset."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Cleaned v2 dataset not found: {DATA_FILE}")
    print(f"Loading cleaned v2 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    print(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")
    return df


def create_revised_feature_whitelist(df: pd.DataFrame) -> pd.DataFrame:
    """Create revised Model A feature whitelist with ventilation sensitivity-only."""
    rows: list[dict[str, Any]] = []

    for feature in MAIN_FEATURES:
        rows.append(
            {
                "feature_name": feature,
                "role": "main",
                "feature_type": infer_feature_type(df, feature),
                "leakage_risk": "low",
                "reason": "Low-information feature retained in the main restricted screening model.",
                "dissertation_note": "Main Model A predictor for transparent technical screening without BER output leakage.",
            }
        )

    sensitivity_reasons = {
        "ventilationmethod": "Moved to sensitivity-only because ventilation method is a BER/DEAP input and may be closer to technical assessment than simple observable screening data.",
        "year_of_construction": "Sensitivity-only because construction_period is the main age proxy and avoids redundant age encoding.",
        "construction_age": "Sensitivity-only because construction_period is the main age proxy and construction_age can create temporal redundancy.",
        "floor_area_band": "Sensitivity-only because groundfloorarea_sq_m is the main floor-area feature.",
        "assessment_year": "Sensitivity-only because it may capture assessment timing and policy/process changes rather than dwelling characteristics.",
        "purposeofrating": "Sensitivity-only because assessment context may introduce selection effects.",
    }
    sensitivity_leakage = {
        "ventilationmethod": "medium",
        "year_of_construction": "low",
        "construction_age": "medium",
        "floor_area_band": "medium",
        "assessment_year": "low",
        "purposeofrating": "medium",
    }
    for feature in SENSITIVITY_FEATURES:
        rows.append(
            {
                "feature_name": feature,
                "role": "sensitivity",
                "feature_type": infer_feature_type(df, feature),
                "leakage_risk": sensitivity_leakage[feature],
                "reason": sensitivity_reasons[feature],
                "dissertation_note": "Available for sensitivity checks, not for the primary Model A specification.",
            }
        )

    for feature in EXCLUDED_FEATURES:
        if feature not in df.columns:
            continue
        if feature in HIGH_LEAKAGE_FEATURES:
            leakage = "high"
            reason = "Excluded because it is a target, rating output, or direct BER/DEAP output component."
        else:
            leakage = "medium"
            reason = "Excluded from Model A because it is a detailed BER technical input, not a low-information screening feature."
        rows.append(
            {
                "feature_name": feature,
                "role": "excluded",
                "feature_type": infer_feature_type(df, feature),
                "leakage_risk": leakage,
                "reason": reason,
                "dissertation_note": "Do not use as a Model A predictor.",
            }
        )

    whitelist = pd.DataFrame(rows)
    whitelist.to_csv(OUTPUTS["feature_whitelist_v2"], index=False)
    return whitelist


def create_dwelling_type_stability_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create dwelling-type count/median support table for EDA interpretation."""
    work = pd.DataFrame(
        {
            "dwellingtypedescr": df["dwellingtypedescr"].astype("object").where(df["dwellingtypedescr"].notna(), "Missing"),
            "berrating": as_numeric(df, "berrating"),
            "co2rating": as_numeric(df, "co2rating"),
        }
    )
    table = (
        work.groupby("dwellingtypedescr", dropna=False)
        .agg(
            count=("dwellingtypedescr", "size"),
            mean_berrating=("berrating", "mean"),
            median_berrating=("berrating", "median"),
            berrating_percentile_25=("berrating", lambda x: x.quantile(0.25)),
            berrating_percentile_75=("berrating", lambda x: x.quantile(0.75)),
            mean_co2rating=("co2rating", "mean"),
            median_co2rating=("co2rating", "median"),
            co2rating_percentile_25=("co2rating", lambda x: x.quantile(0.25)),
            co2rating_percentile_75=("co2rating", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    table["percent_of_dataset"] = table["count"].map(lambda count: percent(count, len(df)))
    table["interpret_headline_flag"] = np.where(table["count"] >= 5000, "yes", "no")

    def caution(row: pd.Series) -> str:
        dwelling = str(row["dwellingtypedescr"])
        if dwelling in GENERIC_OR_SURPRISING_DWELLING_TYPES:
            return (
                "Generic or surprising category; do not overinterpret unless count is sufficient "
                "and median patterns support the mean."
            )
        if row["count"] < 5000:
            return (
                "Small category; do not use as a headline finding unless supported by medians "
                "and sensitivity checks."
            )
        return "Headline interpretation acceptable only with count and median support."

    table["caution_note"] = table.apply(caution, axis=1)
    table = table[
        [
            "dwellingtypedescr",
            "count",
            "percent_of_dataset",
            "mean_berrating",
            "median_berrating",
            "berrating_percentile_25",
            "berrating_percentile_75",
            "mean_co2rating",
            "median_co2rating",
            "co2rating_percentile_25",
            "co2rating_percentile_75",
            "interpret_headline_flag",
            "caution_note",
        ]
    ].sort_values("mean_berrating", ascending=False)
    table.to_csv(OUTPUTS["dwelling_type_stability"], index=False)
    return table


def create_negative_construction_age_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int, float, int]:
    """Create construction-age issue summary and examples."""
    age = as_numeric(df, "construction_age")
    negative_mask = age < 0
    negative_count = int(negative_mask.sum())
    negative_percent = percent(negative_count, len(df))
    missing_count = int(age.isna().sum())
    recommendation = (
        "Because construction_age < 0 is logically inconsistent and very rare, exclude these records from the "
        "modelling view or exclude them from any sensitivity model using construction_age."
    )

    summary = pd.DataFrame(
        [
            {
                "total_rows": len(df),
                "count_construction_age_lt_0": negative_count,
                "percent_construction_age_lt_0": negative_percent,
                "count_missing_construction_age": missing_count,
                "recommendation": recommendation,
            }
        ]
    )
    summary.to_csv(OUTPUTS["negative_age_check"], index=False)

    example_columns = [
        "countyname",
        "dwellingtypedescr",
        "assessment_year",
        "year_of_construction",
        "construction_age",
        "berrating",
        "co2rating",
    ]
    examples = df.loc[negative_mask, [col for col in example_columns if col in df.columns]].head(100).copy()
    examples.to_csv(OUTPUTS["negative_age_examples"], index=False)
    return summary, examples, negative_count, negative_percent, missing_count


def create_modelling_view_policy() -> pd.DataFrame:
    """Create Model A modelling view policy table."""
    rows = [
        {
            "policy_item": "base_cleaned_dataset",
            "policy": "Base cleaned dataset remains unchanged.",
            "implementation_note": "Do not overwrite data/processed/ber_clean_existing_v2.parquet.",
        },
        {
            "policy_item": "negative_construction_age",
            "policy": "Model A training view should exclude construction_age < 0 records if construction_age is used.",
            "implementation_note": "If construction_age is not used in the main model, these records do not affect the main feature set.",
        },
        {
            "policy_item": "conservative_quality_filter",
            "policy": "If construction_age is not used in the main model, negative-age records can still be excluded as a conservative modelling-quality filter.",
            "implementation_note": "Document row count change if this filter is applied in the training script.",
        },
        {
            "policy_item": "year_2026",
            "policy": "2026 remains sensitivity/holdout, not main test.",
            "implementation_note": "Use 2025 as test and keep 2026 separate because it contains post-scale-change records.",
        },
        {
            "policy_item": "missing_categorical_values",
            "policy": "Missing categorical values should be encoded as explicit Missing categories.",
            "implementation_note": "Apply within the modelling pipeline, fitted on train and applied consistently to validation/test/holdout.",
        },
        {
            "policy_item": "top_risk_thresholds",
            "policy": "Top-risk thresholds must be learned from training data only.",
            "implementation_note": "Never calculate top-decile/quintile thresholds using validation, test, or holdout data.",
        },
    ]
    policy = pd.DataFrame(rows)
    policy.to_csv(OUTPUTS["modelling_view_policy"], index=False)
    return policy


def create_target_hierarchy() -> pd.DataFrame:
    """Create target hierarchy table with screening as primary."""
    rows = [
        {
            "task_priority": "primary",
            "task_name": "binary/ranking screening of high-priority dwellings",
            "targets": "high_ber_top_10_percent; high_ber_top_20_percent; high_co2_top_10_percent; high_co2_top_20_percent",
            "metrics": "top-decile recall; top-quintile recall; precision in top-risk decile; lift versus random; ROC-AUC for top-quartile high-energy/high-CO2 classification",
            "note": "Main Model A value is screening high-priority technical cases using low-information features.",
        },
        {
            "task_priority": "secondary",
            "task_name": "continuous regression",
            "targets": "berrating; co2rating",
            "metrics": "MAE; RMSE; R2",
            "note": "Continuous regression supports interpretation and calibration, but is secondary to high-priority screening.",
        },
    ]
    hierarchy = pd.DataFrame(rows)
    hierarchy.to_csv(OUTPUTS["target_hierarchy"], index=False)
    return hierarchy


def write_model_b_note() -> None:
    """Write lightweight Model B benchmark note."""
    note = """# Model B Lightweight Benchmark Note

Model B is retained as an optional/lightweight benchmark ceiling.

It may use selected detailed BER technical inputs, excluding direct output variables such as `energyrating`, `berrating`, `co2rating`, `epc`, `cpc`, delivered-energy components, primary-energy components and CO2 output components.

Its purpose is to estimate how much additional predictive or ranking performance is available when technical survey inputs are known.

Model B is not the core dissertation model. The core dissertation argument rests on data validation, EDA, Model A restricted screening, SHAP for Model A, and a transparent BER-based technical priority score.

Model B should not be overclaimed as independent discovery of actual energy behaviour. It explains modelled BER/DEAP asset-performance outputs and may partly reconstruct technical assessment logic.

Model B may be attempted after Model A is complete.
"""
    OUTPUTS["model_b_note"].write_text(note, encoding="utf-8")


def main() -> None:
    """Run the pre-training patch."""
    ensure_dirs()
    data_source_status = fix_data_source_log()
    df = load_dataset()
    whitelist = create_revised_feature_whitelist(df)
    dwelling_stability = create_dwelling_type_stability_table(df)
    _, _, negative_count, negative_percent, _missing_age_count = create_negative_construction_age_tables(df)
    create_modelling_view_policy()
    create_target_hierarchy()
    write_model_b_note()

    main_features = whitelist.loc[whitelist["role"].eq("main"), "feature_name"].tolist()
    sensitivity_features = whitelist.loc[whitelist["role"].eq("sensitivity"), "feature_name"].tolist()
    headline_counts = dwelling_stability["interpret_headline_flag"].value_counts().to_dict()

    print("\nPre-training patch complete.")
    print(f"data_source_log.md status: {data_source_status}")
    print("Revised main Model A features:")
    for feature in main_features:
        print(f"- {feature}")
    print("Sensitivity features:")
    for feature in sensitivity_features:
        print(f"- {feature}")
    print(f"construction_age < 0 count: {negative_count:,} ({negative_percent:.6f}%)")
    print(
        "Dwelling-type headline flags: "
        f"yes={int(headline_counts.get('yes', 0))}, no={int(headline_counts.get('no', 0))}"
    )
    print("Primary modelling task: binary/ranking screening of high-priority dwellings")
    print(f"Model B note: {OUTPUTS['model_b_note']}")
    print(f"Feature whitelist v2: {OUTPUTS['feature_whitelist_v2']}")
    print(f"Data source log: {DATA_SOURCE_LOG}")


if __name__ == "__main__":
    main()
