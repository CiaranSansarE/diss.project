"""Validate cleaned BER v2 before EDA.

This script checks the cleaned v2 dataset, audits the feature inventory, reviews
leakage-risk groupings, tests temporal split feasibility, and creates explicit
feature lists for later Model A and Model B work.

No raw data, canonical data, cleaned data, charts, or models are modified or
created here. The outputs are validation tables and notes only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
FEATURE_INVENTORY_FILE = PROJECT_ROOT / "outputs" / "tables" / "feature_group_inventory_v2.csv"
DATA_SOURCE_LOG = PROJECT_ROOT / "reports" / "notes" / "data_source_log.md"
CANONICAL_NOTES = PROJECT_ROOT / "reports" / "notes" / "canonical_extract_notes.md"
CLEANING_NOTES = PROJECT_ROOT / "reports" / "notes" / "cleaning_v2_notes.md"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

OUTPUTS = {
    "dataset_checks": TABLES_DIR / "pre_eda_v2_dataset_checks.csv",
    "feature_inventory_audit": TABLES_DIR / "pre_eda_v2_feature_inventory_audit.csv",
    "unassigned_columns": TABLES_DIR / "pre_eda_v2_unassigned_columns.csv",
    "leakage_risk_counts": TABLES_DIR / "pre_eda_v2_leakage_risk_counts.csv",
    "uncertainty_penalty_summary": TABLES_DIR / "pre_eda_v2_uncertainty_penalty_summary.csv",
    "year_counts": TABLES_DIR / "pre_eda_v2_year_counts.csv",
    "scale_change_by_year": TABLES_DIR / "pre_eda_v2_scale_change_by_year.csv",
    "temporal_split_options": TABLES_DIR / "pre_eda_v2_temporal_split_options.csv",
    "model_a_whitelist": TABLES_DIR / "model_a_restricted_feature_whitelist_v1.csv",
    "model_b_candidates": TABLES_DIR / "model_b_full_technical_candidate_features_v1.csv",
    "high_leakage_excluded": TABLES_DIR / "high_leakage_excluded_features_v1.csv",
    "notes": NOTES_DIR / "pre_eda_validation_v2_notes.md",
}

MODEL_A_CANDIDATES = [
    "countyname",
    "dwellingtypedescr",
    "year_of_construction",
    "construction_age",
    "construction_period",
    "groundfloorarea_sq_m",
    "floor_area_band",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "ventilationmethod",
    "assessment_year",
    "purposeofrating",
]

MODEL_A_FEATURE_TYPES = {
    "countyname": "categorical",
    "dwellingtypedescr": "categorical",
    "year_of_construction": "numeric",
    "construction_age": "numeric",
    "construction_period": "categorical",
    "groundfloorarea_sq_m": "numeric",
    "floor_area_band": "categorical",
    "mainspaceheatingfuel": "categorical",
    "mainwaterheatingfuel": "categorical",
    "ventilationmethod": "categorical",
    "assessment_year": "date",
    "purposeofrating": "categorical",
}

DIRECT_OUTPUT_EXACT_FEATURES = {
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
    "deliverenergymainspace",
    "primaryenergylighting",
    "primaryenergypumpsfans",
    "primaryenergymainwater",
    "primaryenergymainspace",
    "co2lighting",
    "co2pumpsfans",
    "co2mainwater",
    "co2mainspace",
    "deliveredenergysecondaryspace",
    "deliveredenergysupplementarywater",
    "co2secondaryspace",
    "co2supplementarywater",
    "primaryenergysecondaryspace",
    "primaryenergysupplementarywater",
}

DIRECT_OUTPUT_PREFIXES = (
    "deliveredenergy",
    "delivered_energy",
    "deliverenergy",
    "primaryenergy",
    "primary_energy",
    "co2",
    "totalprimaryenergy",
    "totalco2",
)

DIRECT_OUTPUT_SUBSTRINGS = (
    "deliveredenergy",
    "primaryenergy",
    "totalprimaryenergy",
    "totalco2",
    "co2emissions",
)

RENEWABLE_OUTPUT_HINTS = (
    "renewep",
    "renewableenergy",
    "renewable_energy",
    "renewableelectricity",
    "export",
    "generated",
    "generation",
)


def ensure_output_dirs() -> None:
    """Create output directories if they are missing."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def percent(numerator: float, denominator: float) -> float:
    """Return a percentage, guarding against zero denominators."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def bool_count(series: pd.Series) -> int:
    """Count truthy values after safely filling missing values."""
    if series.empty:
        return 0
    return int(series.fillna(False).astype(bool).sum())


def clean_text(value: Any) -> str:
    """Normalise missing text values for inventory columns."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def read_optional_text_file(path: Path) -> str:
    """Read a notes file if it exists as a file."""
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def audit_data_source_log(path: Path) -> list[dict[str, Any]]:
    """Audit whether data_source_log.md exists and contains key provenance text."""
    rows: list[dict[str, Any]] = []

    if path.is_file():
        text = read_optional_text_file(path)
        rows.extend(
            [
                {
                    "check_name": "data_source_log_exists_as_file",
                    "value": "yes",
                    "detail": str(path.relative_to(PROJECT_ROOT)),
                },
                {
                    "check_name": "data_source_log_approx_file_size_bytes",
                    "value": path.stat().st_size,
                    "detail": "File size in bytes.",
                },
                {
                    "check_name": "data_source_log_contains_downloaded_on",
                    "value": "yes" if "Downloaded on" in text else "no",
                    "detail": "Checks for the phrase 'Downloaded on'.",
                },
                {
                    "check_name": "data_source_log_contains_raw_file_name",
                    "value": "yes" if "BERPublicsearch (DATASET).xlsx" in text else "no",
                    "detail": "Checks for the raw Excel file name.",
                },
                {
                    "check_name": "data_source_log_contains_source_url",
                    "value": "yes" if "http://" in text or "https://" in text else "no",
                    "detail": "Checks for a URL string.",
                },
            ]
        )
    elif path.exists() and path.is_dir():
        rows.extend(
            [
                {
                    "check_name": "data_source_log_exists_as_file",
                    "value": "no",
                    "detail": f"{path.relative_to(PROJECT_ROOT)} exists as a directory, not a file.",
                },
                {
                    "check_name": "data_source_log_status",
                    "value": "directory",
                    "detail": "Create a readable markdown file later if provenance wording is needed.",
                },
            ]
        )
    else:
        rows.extend(
            [
                {
                    "check_name": "data_source_log_exists_as_file",
                    "value": "no",
                    "detail": f"{path.relative_to(PROJECT_ROOT)} does not exist.",
                },
                {
                    "check_name": "data_source_log_status",
                    "value": "missing",
                    "detail": "Create this file later if supervisor-facing source provenance is needed.",
                },
            ]
        )

    return rows


def get_inventory_lookup(inventory: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Create a feature-name lookup from the feature inventory."""
    if "feature_name" not in inventory.columns:
        raise ValueError("feature_group_inventory_v2.csv must include a feature_name column.")
    return inventory.set_index("feature_name", drop=False).to_dict(orient="index")


def get_inventory_value(
    feature_name: str,
    inventory_lookup: dict[str, dict[str, Any]],
    column_name: str,
    default: str = "",
) -> str:
    """Fetch a value from the inventory lookup for a feature."""
    row = inventory_lookup.get(feature_name, {})
    return clean_text(row.get(column_name, default))


def classify_leakage_for_counts(value: Any) -> str:
    """Bucket leakage-risk values into requested categories."""
    cleaned = clean_text(value).lower()
    if cleaned == "":
        return "missing_or_blank_leakage_risk"
    if cleaned in {"low", "medium", "high"}:
        return f"{cleaned}_leakage"
    return "other_values"


def is_direct_output_feature(feature_name: str) -> bool:
    """Identify targets and direct BER/DEAP output components."""
    name = feature_name.lower()
    if name in DIRECT_OUTPUT_EXACT_FEATURES:
        return True
    if any(name.startswith(prefix) for prefix in DIRECT_OUTPUT_PREFIXES):
        return True
    if any(substring in name for substring in DIRECT_OUTPUT_SUBSTRINGS):
        return True
    if "renew" in name and any(hint in name for hint in RENEWABLE_OUTPUT_HINTS):
        return True
    return False


def high_leakage_reason(feature_name: str) -> tuple[str, str]:
    """Return reason and leakage type for a high-leakage excluded feature."""
    name = feature_name.lower()
    if name in {"berrating", "co2rating"}:
        return (
            "Main target variable; using it as a predictor would directly leak the outcome.",
            "target",
        )
    if name == "energyrating":
        return (
            "BER rating band derived from BER performance; unsuitable as a predictor.",
            "derived_rating_component",
        )
    if name in {"epc", "cpc", "totalprimaryenergyfact", "totalco2emissions"}:
        return (
            "Direct BER/DEAP output or closely related calculated performance component.",
            "direct_output",
        )
    if name.startswith(("delivered", "deliver", "primary", "co2")):
        return (
            "Delivered-energy, primary-energy, or CO2 component output that may reconstruct the target.",
            "derived_rating_component",
        )
    if "renew" in name:
        return (
            "Renewable output field that may encode post-treatment BER calculation information.",
            "post-treatment_output",
        )
    return (
        "High-leakage calculated output according to feature inventory or naming pattern.",
        "direct_output",
    )


def classify_model_b_group(feature_name: str) -> str | None:
    """Classify detailed technical inputs into Model B candidate groups."""
    name = feature_name.lower()

    if is_direct_output_feature(name):
        return None

    if name.startswith("uvalue") or "thermalbridging" in name:
        return "fabric U-values"

    if any(
        token in name
        for token in [
            "area",
            "volume",
            "storey",
            "storeys",
            "height",
            "width",
            "length",
            "orientation",
            "exposed",
        ]
    ):
        return "geometry/area variables"

    if any(
        token in name
        for token in [
            "hsmain",
            "hssecondary",
            "secondaryspace",
            "mainspaceheating",
            "spaceheating",
            "heatpump",
            "boiler",
            "heatingfuel",
            "heatingsystem",
        ]
    ):
        return "heating system variables"

    if any(
        token in name
        for token in [
            "whmain",
            "waterheating",
            "hotwater",
            "water_heating",
            "cylinder",
            "storage",
        ]
    ):
        return "hot-water system variables"

    if any(
        token in name
        for token in [
            "ventilation",
            "permeability",
            "airtight",
            "airchange",
            "chimney",
            "flue",
            "fan",
            "draught",
        ]
    ):
        return "ventilation/airtightness variables"

    if "lighting" in name and not is_direct_output_feature(name):
        return "lighting variables"

    if any(token in name for token in ["solar", "pv", "renew", "biomass", "wind"]) and not is_direct_output_feature(name):
        return "renewables presence/technology fields"

    return None


def infer_feature_type(feature_name: str, df: pd.DataFrame) -> str:
    """Infer a simple feature type for a cleaned v2 column."""
    if feature_name not in df.columns:
        return "missing"
    if feature_name.startswith("flag_") or str(df[feature_name].dtype) == "bool":
        return "flag"
    if "date" in feature_name or feature_name.endswith("_year") or feature_name == "assessment_year":
        return "date"
    if pd.api.types.is_numeric_dtype(df[feature_name]):
        return "numeric"
    return "categorical"


def save_dataset_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Create and save the dataset-level checks table."""
    row_count, column_count = df.shape
    scale_change_count = bool_count(df["flag_after_ber_scale_change"]) if "flag_after_ber_scale_change" in df else 0
    assessment_year_min = df["assessment_year"].min() if "assessment_year" in df else np.nan
    assessment_year_max = df["assessment_year"].max() if "assessment_year" in df else np.nan

    rows: list[dict[str, Any]] = [
        {"check_name": "dataset_path", "value": str(DATA_FILE.relative_to(PROJECT_ROOT)), "detail": "Cleaned v2 input."},
        {"check_name": "row_count", "value": row_count, "detail": "Rows in cleaned v2."},
        {"check_name": "column_count", "value": column_count, "detail": "Columns in cleaned v2."},
        {"check_name": "assessment_year_min", "value": assessment_year_min, "detail": "Minimum assessment_year."},
        {"check_name": "assessment_year_max", "value": assessment_year_max, "detail": "Maximum assessment_year."},
        {
            "check_name": "flag_after_ber_scale_change_count",
            "value": scale_change_count,
            "detail": "Rows flagged after the 24 May 2026 BER display-scale change.",
        },
        {
            "check_name": "flag_after_ber_scale_change_percent",
            "value": percent(scale_change_count, row_count),
            "detail": "Percent of cleaned v2 rows flagged after the scale change.",
        },
        {
            "check_name": "uncertainty_penalty_exists",
            "value": "yes" if "uncertainty_penalty" in df.columns else "no",
            "detail": "Required for later uncertainty-aware interpretation.",
        },
        {
            "check_name": "berrating_exists",
            "value": "yes" if "berrating" in df.columns else "no",
            "detail": "Main energy target.",
        },
        {
            "check_name": "co2rating_exists",
            "value": "yes" if "co2rating" in df.columns else "no",
            "detail": "Main emissions target.",
        },
        {
            "check_name": "energyrating_exists",
            "value": "yes" if "energyrating" in df.columns else "no",
            "detail": "Secondary descriptive target/rating band.",
        },
        {
            "check_name": "canonical_notes_exists",
            "value": "yes" if CANONICAL_NOTES.is_file() else "no",
            "detail": str(CANONICAL_NOTES.relative_to(PROJECT_ROOT)),
        },
        {
            "check_name": "cleaning_v2_notes_exists",
            "value": "yes" if CLEANING_NOTES.is_file() else "no",
            "detail": str(CLEANING_NOTES.relative_to(PROJECT_ROOT)),
        },
    ]
    rows.extend(audit_data_source_log(DATA_SOURCE_LOG))

    checks = pd.DataFrame(rows)
    checks.to_csv(OUTPUTS["dataset_checks"], index=False)
    return checks


def save_feature_inventory_audit(df: pd.DataFrame, inventory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit coverage and duplicates in feature_group_inventory_v2.csv."""
    cleaned_columns = set(df.columns)
    inventory_features = set(inventory["feature_name"].astype(str))
    missing_from_inventory = sorted(cleaned_columns - inventory_features)
    inventory_not_in_cleaned = sorted(inventory_features - cleaned_columns)
    duplicated_mask = inventory["feature_name"].duplicated(keep=False)
    duplicated_count = int(duplicated_mask.sum())

    audit_rows = [
        {
            "check_name": "feature_inventory_path",
            "value": str(FEATURE_INVENTORY_FILE.relative_to(PROJECT_ROOT)),
            "detail": "Current feature inventory.",
        },
        {
            "check_name": "feature_inventory_row_count",
            "value": len(inventory),
            "detail": "Rows in feature_group_inventory_v2.csv.",
        },
        {
            "check_name": "cleaned_v2_column_count",
            "value": len(df.columns),
            "detail": "Columns in cleaned v2.",
        },
        {
            "check_name": "all_cleaned_columns_in_inventory",
            "value": "yes" if not missing_from_inventory else "no",
            "detail": f"{len(missing_from_inventory)} cleaned columns missing from inventory.",
        },
        {
            "check_name": "all_inventory_rows_in_cleaned_v2",
            "value": "yes" if not inventory_not_in_cleaned else "no",
            "detail": f"{len(inventory_not_in_cleaned)} inventory rows not present in cleaned v2.",
        },
        {
            "check_name": "unassigned_or_missing_feature_count",
            "value": len(missing_from_inventory),
            "detail": "Cleaned v2 columns absent from feature inventory; review manually if non-zero.",
        },
        {
            "check_name": "duplicated_feature_name_rows",
            "value": duplicated_count,
            "detail": "Duplicated feature-name rows in the inventory.",
        },
    ]
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUTPUTS["feature_inventory_audit"], index=False)

    unassigned = pd.DataFrame(
        [
            {
                "feature_name": feature,
                "status": "missing_from_feature_group_inventory_v2",
                "review_note": "Do not guess feature use; assign leakage risk and modelling role before EDA/model use.",
            }
            for feature in missing_from_inventory
        ],
        columns=["feature_name", "status", "review_note"],
    )
    unassigned.to_csv(OUTPUTS["unassigned_columns"], index=False)
    return audit, unassigned


def save_leakage_risk_counts(inventory: pd.DataFrame) -> pd.DataFrame:
    """Count leakage, feature groups, and use flags from the inventory."""
    rows: list[dict[str, Any]] = []

    leakage_counts = inventory["leakage_risk"].map(classify_leakage_for_counts).value_counts(dropna=False)
    requested_leakage_order = [
        "low_leakage",
        "medium_leakage",
        "high_leakage",
        "missing_or_blank_leakage_risk",
        "other_values",
    ]
    for category in requested_leakage_order:
        rows.append({"audit_dimension": "leakage_risk", "category": category, "count": int(leakage_counts.get(category, 0))})

    for column in [
        "feature_group",
        "use_in_restricted_screening_model",
        "use_in_full_technical_explanatory_model",
        "use_in_clustering",
        "use_in_priority_score",
    ]:
        if column not in inventory.columns:
            rows.append({"audit_dimension": column, "category": "missing_column", "count": 0})
            continue
        counts = inventory[column].fillna("").astype(str).str.strip().replace("", "blank").value_counts(dropna=False)
        for category, count in counts.items():
            rows.append({"audit_dimension": column, "category": category, "count": int(count)})

    counts_df = pd.DataFrame(rows)
    counts_df.to_csv(OUTPUTS["leakage_risk_counts"], index=False)
    return counts_df


def save_uncertainty_penalty_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Summarise uncertainty_penalty if present."""
    rows: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"exists": "no", "mean": np.nan, "max": np.nan}

    if "uncertainty_penalty" not in df.columns:
        rows.append(
            {
                "summary_type": "availability",
                "metric": "uncertainty_penalty_exists",
                "value": "no",
                "row_count": np.nan,
                "note": "Column is missing from cleaned v2.",
            }
        )
    else:
        series = pd.to_numeric(df["uncertainty_penalty"], errors="coerce")
        metrics.update({"exists": "yes", "mean": float(series.mean()), "max": float(series.max())})
        summary_values = {
            "count": int(series.count()),
            "missing": int(series.isna().sum()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "min": float(series.min()),
            "max": float(series.max()),
            "percentile_25": float(series.quantile(0.25)),
            "percentile_75": float(series.quantile(0.75)),
            "percentile_95": float(series.quantile(0.95)),
            "percentile_99": float(series.quantile(0.99)),
            "rows_equal_0": int((series == 0).sum()),
            "rows_greater_than_0": int((series > 0).sum()),
            "rows_greater_equal_2": int((series >= 2).sum()),
            "rows_greater_equal_5": int((series >= 5).sum()),
        }
        for metric, value in summary_values.items():
            rows.append({"summary_type": "metric", "metric": metric, "value": value, "row_count": np.nan, "note": ""})

        value_counts = series.value_counts(dropna=False).head(10)
        for value, count in value_counts.items():
            rows.append(
                {
                    "summary_type": "top_value_count",
                    "metric": "uncertainty_penalty_value",
                    "value": value,
                    "row_count": int(count),
                    "note": "Top 10 most common values.",
                }
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUTS["uncertainty_penalty_summary"], index=False)
    return summary, metrics


def save_year_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Create assessment-year summaries before EDA."""
    if "assessment_year" not in df.columns:
        year_counts = pd.DataFrame()
    else:
        working = df.copy()
        working["flag_after_ber_scale_change"] = (
            working["flag_after_ber_scale_change"].fillna(False).astype(bool)
            if "flag_after_ber_scale_change" in working
            else False
        )
        year_counts = (
            working.groupby("assessment_year", dropna=False)
            .agg(
                row_count=("assessment_year", "size"),
                mean_berrating=("berrating", "mean") if "berrating" in working else ("assessment_year", "size"),
                median_berrating=("berrating", "median") if "berrating" in working else ("assessment_year", "size"),
                mean_co2rating=("co2rating", "mean") if "co2rating" in working else ("assessment_year", "size"),
                median_co2rating=("co2rating", "median") if "co2rating" in working else ("assessment_year", "size"),
                flag_after_ber_scale_change_count=("flag_after_ber_scale_change", "sum"),
            )
            .reset_index()
        )
        year_counts["percent_of_cleaned_dataset"] = year_counts["row_count"].map(lambda count: percent(count, len(df)))
        year_counts["percent_of_year_flagged_after_ber_scale_change"] = year_counts.apply(
            lambda row: percent(row["flag_after_ber_scale_change_count"], row["row_count"]), axis=1
        )

    year_counts.to_csv(OUTPUTS["year_counts"], index=False)
    return year_counts


def save_scale_change_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise scale-change flag by assessment year."""
    if "assessment_year" not in df.columns or "flag_after_ber_scale_change" not in df.columns:
        scale_by_year = pd.DataFrame(
            columns=[
                "assessment_year",
                "flag_after_ber_scale_change",
                "row_count",
                "percent_of_total_cleaned_dataset",
                "percent_within_assessment_year",
            ]
        )
    else:
        working = df[["assessment_year", "flag_after_ber_scale_change"]].copy()
        working["flag_after_ber_scale_change"] = working["flag_after_ber_scale_change"].fillna(False).astype(bool)
        scale_by_year = (
            working.groupby(["assessment_year", "flag_after_ber_scale_change"], dropna=False)
            .size()
            .reset_index(name="row_count")
        )
        year_totals = scale_by_year.groupby("assessment_year")["row_count"].transform("sum")
        scale_by_year["percent_of_total_cleaned_dataset"] = scale_by_year["row_count"].map(lambda count: percent(count, len(df)))
        scale_by_year["percent_within_assessment_year"] = [
            percent(count, total) for count, total in zip(scale_by_year["row_count"], year_totals)
        ]

    scale_by_year.to_csv(OUTPUTS["scale_change_by_year"], index=False)
    return scale_by_year


def split_mask(df: pd.DataFrame, option: str, split_name: str) -> pd.Series:
    """Return a Boolean mask for a named temporal split option."""
    years = pd.to_numeric(df["assessment_year"], errors="coerce")
    if option == "Option A":
        conditions = {
            "train": years <= 2023,
            "validation": years == 2024,
            "test": years >= 2025,
        }
    elif option == "Option B":
        conditions = {
            "train": years <= 2023,
            "validation": years == 2024,
            "test": years == 2025,
            "sensitivity_or_holdout": years == 2026,
        }
    elif option == "Option C":
        conditions = {
            "train": years <= 2022,
            "validation": years == 2023,
            "test": years == 2024,
            "future_holdout": years >= 2025,
        }
    else:
        raise ValueError(f"Unknown temporal split option: {option}")
    return conditions[split_name].fillna(False)


def save_temporal_split_options(df: pd.DataFrame) -> tuple[pd.DataFrame, str, str]:
    """Create temporal split summaries and choose a provisional recommendation."""
    if "assessment_year" not in df.columns:
        split_options = pd.DataFrame()
        split_options.to_csv(OUTPUTS["temporal_split_options"], index=False)
        return split_options, "needs_review", "assessment_year is missing."

    rows: list[dict[str, Any]] = []
    split_plan = {
        "Option A": ["train", "validation", "test"],
        "Option B": ["train", "validation", "test", "sensitivity_or_holdout"],
        "Option C": ["train", "validation", "test", "future_holdout"],
    }

    scale_flag = (
        df["flag_after_ber_scale_change"].fillna(False).astype(bool)
        if "flag_after_ber_scale_change" in df
        else pd.Series(False, index=df.index)
    )

    for option, split_names in split_plan.items():
        for split_name in split_names:
            mask = split_mask(df, option, split_name)
            split_df = df.loc[mask]
            scale_count = bool_count(scale_flag.loc[mask])
            rows.append(
                {
                    "split_option": option,
                    "split_name": split_name,
                    "rule": get_split_rule(option, split_name),
                    "row_count": len(split_df),
                    "percent_of_cleaned_dataset": percent(len(split_df), len(df)),
                    "min_assessment_year": split_df["assessment_year"].min() if len(split_df) else np.nan,
                    "max_assessment_year": split_df["assessment_year"].max() if len(split_df) else np.nan,
                    "mean_berrating": split_df["berrating"].mean() if "berrating" in split_df else np.nan,
                    "mean_co2rating": split_df["co2rating"].mean() if "co2rating" in split_df else np.nan,
                    "flag_after_ber_scale_change_count": scale_count,
                    "percent_of_split_flagged_after_ber_scale_change": percent(scale_count, len(split_df)),
                }
            )

    split_options = pd.DataFrame(rows)
    split_options.to_csv(OUTPUTS["temporal_split_options"], index=False)

    option_a_test = split_options[(split_options["split_option"] == "Option A") & (split_options["split_name"] == "test")]
    option_b_2026 = split_options[
        (split_options["split_option"] == "Option B") & (split_options["split_name"] == "sensitivity_or_holdout")
    ]

    option_a_scale_count = int(option_a_test["flag_after_ber_scale_change_count"].iloc[0]) if not option_a_test.empty else 0
    option_b_2026_count = int(option_b_2026["row_count"].iloc[0]) if not option_b_2026.empty else 0
    option_b_2026_scale_percent = (
        float(option_b_2026["percent_of_split_flagged_after_ber_scale_change"].iloc[0]) if not option_b_2026.empty else 0.0
    )

    if option_a_scale_count > 0 and option_b_2026_count > 0:
        recommendation = "Option B"
        recommendation_note = (
            "Option A places post-scale-change records in the main test set. "
            "Option B keeps 2025 as the main test year and treats 2026 as sensitivity/holdout."
        )
    elif option_b_2026_count > 0 and option_b_2026_scale_percent > 0:
        recommendation = "Option B"
        recommendation_note = "2026 contains scale-change-affected records, so it is best treated as sensitivity/holdout."
    else:
        recommendation = "needs_supervisor_review"
        recommendation_note = "Evidence is ambiguous; review split counts before locking the modelling design."

    return split_options, recommendation, recommendation_note


def get_split_rule(option: str, split_name: str) -> str:
    """Return human-readable split rules."""
    rules = {
        ("Option A", "train"): "assessment_year <= 2023",
        ("Option A", "validation"): "assessment_year == 2024",
        ("Option A", "test"): "assessment_year >= 2025",
        ("Option B", "train"): "assessment_year <= 2023",
        ("Option B", "validation"): "assessment_year == 2024",
        ("Option B", "test"): "assessment_year == 2025",
        ("Option B", "sensitivity_or_holdout"): "assessment_year == 2026",
        ("Option C", "train"): "assessment_year <= 2022",
        ("Option C", "validation"): "assessment_year == 2023",
        ("Option C", "test"): "assessment_year == 2024",
        ("Option C", "future_holdout"): "assessment_year >= 2025",
    }
    return rules[(option, split_name)]


def save_model_a_whitelist(df: pd.DataFrame, inventory_lookup: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Create the restricted low-information screening feature whitelist."""
    rows: list[dict[str, Any]] = []
    for feature in MODEL_A_CANDIDATES:
        if feature not in df.columns:
            continue
        include_main = "no" if feature == "purposeofrating" else "yes"
        include_sensitivity = "yes" if feature == "purposeofrating" else "no"
        reason = (
            "Assessment-context variable; may introduce selection effects, so reserve for sensitivity analysis."
            if feature == "purposeofrating"
            else "Low-information or policy-observable feature suitable for genuine screening."
        )
        caution = (
            "Use only in sensitivity checks because purpose/context may reflect assessment selection rather than dwelling fabric."
            if feature == "purposeofrating"
            else "Do not combine with BER output components or detailed technical calculation outputs in Model A."
        )
        rows.append(
            {
                "feature_name": feature,
                "include_in_main_model": include_main,
                "include_in_sensitivity": include_sensitivity,
                "feature_type": MODEL_A_FEATURE_TYPES.get(feature, infer_feature_type(feature, df)),
                "leakage_risk": get_inventory_value(feature, inventory_lookup, "leakage_risk", "needs_review"),
                "reason_for_inclusion": reason,
                "caution_note": caution,
            }
        )

    whitelist = pd.DataFrame(rows)
    whitelist.to_csv(OUTPUTS["model_a_whitelist"], index=False)
    return whitelist


def save_model_b_candidates(df: pd.DataFrame, inventory: pd.DataFrame, inventory_lookup: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Create full technical explanatory candidate features."""
    rows: list[dict[str, Any]] = []
    for feature in df.columns:
        model_b_group = classify_model_b_group(feature)
        if model_b_group is None:
            continue

        inventory_use = get_inventory_value(feature, inventory_lookup, "use_in_full_technical_explanatory_model", "")
        leakage_risk = get_inventory_value(feature, inventory_lookup, "leakage_risk", "needs_review")

        include_candidate = "yes"
        caution_note = (
            "Use only in the full technical explanatory model. Interpret as explanation of BER/DEAP modelled outputs, "
            "not independent prediction of actual household energy use."
        )
        if clean_text(leakage_risk).lower() == "high" or inventory_use == "no":
            include_candidate = "no"
            caution_note = "Excluded because it is high-leakage or marked unsuitable for the full technical model."

        rows.append(
            {
                "feature_name": feature,
                "feature_group": model_b_group,
                "include_candidate": include_candidate,
                "leakage_risk": leakage_risk,
                "reason_for_inclusion": "Detailed technical input or system descriptor relevant to explaining modelled BER/CO2 outcomes.",
                "caution_note": caution_note,
            }
        )

    candidates = pd.DataFrame(rows).sort_values(["include_candidate", "feature_group", "feature_name"], ascending=[False, True, True])
    candidates.to_csv(OUTPUTS["model_b_candidates"], index=False)
    return candidates


def save_high_leakage_exclusions(df: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    """Create a high-leakage excluded feature list for predictive models."""
    inventory_high = set(
        inventory.loc[inventory["leakage_risk"].fillna("").astype(str).str.lower().eq("high"), "feature_name"].astype(str)
    )
    existing_high_or_output = sorted([feature for feature in df.columns if feature in inventory_high or is_direct_output_feature(feature)])

    rows = []
    for feature in existing_high_or_output:
        reason, leakage_type = high_leakage_reason(feature)
        rows.append(
            {
                "feature_name": feature,
                "reason_excluded": reason,
                "leakage_type": leakage_type,
                "note": "Do not use as a predictor in Model A; generally exclude from predictive models to avoid target leakage.",
            }
        )

    excluded = pd.DataFrame(rows)
    excluded.to_csv(OUTPUTS["high_leakage_excluded"], index=False)
    return excluded


def notes_list(items: list[str]) -> str:
    """Format a markdown bullet list."""
    if not items:
        return "- None"
    return "\n".join(f"- {item}" for item in items)


def write_notes(
    df: pd.DataFrame,
    dataset_checks: pd.DataFrame,
    inventory_audit: pd.DataFrame,
    unassigned: pd.DataFrame,
    leakage_counts: pd.DataFrame,
    uncertainty_metrics: dict[str, Any],
    year_counts: pd.DataFrame,
    split_options: pd.DataFrame,
    split_recommendation: str,
    split_recommendation_note: str,
    model_a: pd.DataFrame,
    model_b: pd.DataFrame,
    high_leakage: pd.DataFrame,
) -> None:
    """Write supervisor-facing pre-EDA validation notes."""
    row_count, column_count = df.shape
    source_log_status = dataset_checks.loc[dataset_checks["check_name"].eq("data_source_log_exists_as_file"), "value"]
    source_log_value = source_log_status.iloc[0] if not source_log_status.empty else "unknown"

    unassigned_names = unassigned["feature_name"].tolist() if not unassigned.empty else []

    leakage_summary = leakage_counts[leakage_counts["audit_dimension"].eq("leakage_risk")]
    leakage_bullets = [
        f"{row['category']}: {int(row['count'])}" for _, row in leakage_summary.iterrows()
    ]

    if "uncertainty_penalty" in df.columns:
        mean_penalty = uncertainty_metrics.get("mean", np.nan)
        max_penalty = uncertainty_metrics.get("max", np.nan)
        if pd.notna(mean_penalty) and mean_penalty < 0.1 and max_penalty <= 2:
            uncertainty_comment = (
                "`uncertainty_penalty` is very low on average. It appears meaningful as a data-quality flag, "
                "but it is sparse and should be interpreted as a light-touch uncertainty indicator rather than a major driver."
            )
        elif pd.notna(mean_penalty) and mean_penalty == 0:
            uncertainty_comment = (
                "`uncertainty_penalty` is suspiciously near-zero for all or almost all rows and should be reviewed before modelling."
            )
        else:
            uncertainty_comment = (
                "`uncertainty_penalty` has non-trivial variation and appears meaningful for uncertainty-aware EDA and sensitivity checks."
            )
    else:
        uncertainty_comment = "`uncertainty_penalty` is missing and should be rebuilt before uncertainty-aware analysis."

    year_min = df["assessment_year"].min() if "assessment_year" in df.columns else "missing"
    year_max = df["assessment_year"].max() if "assessment_year" in df.columns else "missing"
    scale_count = bool_count(df["flag_after_ber_scale_change"]) if "flag_after_ber_scale_change" in df.columns else 0
    scale_percent = percent(scale_count, row_count)

    model_a_main_count = int(model_a["include_in_main_model"].eq("yes").sum()) if not model_a.empty else 0
    model_b_candidate_count = int(model_b["include_candidate"].eq("yes").sum()) if not model_b.empty else 0

    notes = f"""# Pre-EDA Validation V2 Notes

## Dataset Used

- Cleaned v2 dataset: `data/processed/ber_clean_existing_v2.parquet`
- Feature inventory: `outputs/tables/feature_group_inventory_v2.csv`
- Rows: {row_count:,}
- Columns: {column_count:,}
- Assessment-year range: {year_min}-{year_max}

This validation step did not modify the raw Excel file, the canonical parquet, or the cleaned v2 parquet. No EDA charts and no machine-learning models were created.

## Why This Validation Was Needed

Before EDA v2, the project needed a checkpoint to confirm that cleaned v2 is internally consistent, that feature leakage groupings are explicit, that temporal split options are feasible, and that the modelling feature lists match the methodology correction.

This step protects the dissertation from moving into EDA or modelling with unresolved data-lineage, leakage, or split-design issues.

## Source-Notes Check

- `reports/notes/data_source_log.md` exists as a file: {source_log_value}
- `reports/notes/canonical_extract_notes.md` exists as a file: {"yes" if CANONICAL_NOTES.is_file() else "no"}
- `reports/notes/cleaning_v2_notes.md` exists as a file: {"yes" if CLEANING_NOTES.is_file() else "no"}

If `data_source_log.md` is a directory or missing, source provenance should be cleaned up before final dissertation submission.

## Feature Inventory Audit Result

- Feature inventory rows: {int(inventory_audit.loc[inventory_audit["check_name"].eq("feature_inventory_row_count"), "value"].iloc[0])}
- Cleaned v2 columns: {column_count}
- Unassigned cleaned columns: {len(unassigned)}
- Duplicated feature-name rows: {int(inventory_audit.loc[inventory_audit["check_name"].eq("duplicated_feature_name_rows"), "value"].iloc[0])}

Any unassigned columns should be reviewed before use in EDA or modelling.

## Unassigned Columns

{notes_list(unassigned_names)}

## Leakage Risk Counts

{notes_list(leakage_bullets)}

The feature inventory keeps targets, restricted screening features, full technical explanatory features, high-leakage variables, clustering fields, and priority-score fields separate.

## Uncertainty Penalty Findings

{uncertainty_comment}

- Mean `uncertainty_penalty`: {uncertainty_metrics.get("mean", "missing")}
- Maximum `uncertainty_penalty`: {uncertainty_metrics.get("max", "missing")}

The detailed distribution is saved to `outputs/tables/pre_eda_v2_uncertainty_penalty_summary.csv`.

## Year-by-Year Data Distribution

The cleaned v2 dataset spans assessment years {year_min}-{year_max}. Year-level counts, mean/median `berrating`, mean/median `co2rating`, and scale-change flags are saved to:

`outputs/tables/pre_eda_v2_year_counts.csv`

EDA v2 should inspect these counts before interpreting time trends or choosing final modelling splits.

## Scale-Change Issue

The cleaned v2 dataset contains {scale_count:,} records after the 24 May 2026 BER display-scale change, equal to {scale_percent}% of cleaned v2.

These records remain in v2 but are flagged using `flag_after_ber_scale_change`. They should be visible in EDA and handled through sensitivity analysis before final modelling claims.

## Temporal Split Recommendation

Recommended provisional option: **{split_recommendation}**

{split_recommendation_note}

The split comparison table is saved to:

`outputs/tables/pre_eda_v2_temporal_split_options.csv`

This is a pre-EDA recommendation, not a final modelling decision. Supervisor review is still appropriate before locking the split.

## Model A Whitelist Summary

Model A is the restricted low-information screening model.

- Main Model A features: {model_a_main_count}
- Sensitivity-only Model A features: {int(model_a["include_in_sensitivity"].eq("yes").sum()) if not model_a.empty else 0}
- Output file: `outputs/tables/model_a_restricted_feature_whitelist_v1.csv`

The whitelist excludes BER targets, rating outputs, detailed U-values, heating efficiencies, output components, and renewable output fields.

## Model B Candidate Summary

Model B is the full technical explanatory model.

- Candidate Model B technical features: {model_b_candidate_count}
- Output file: `outputs/tables/model_b_full_technical_candidate_features_v1.csv`

These features should be interpreted as explanatory or diagnostic for modelled BER/CO2 outcomes. They should not be presented as independent discovery of actual household energy use.

## High-Leakage Exclusion Warning

- High-leakage excluded features: {len(high_leakage)}
- Output file: `outputs/tables/high_leakage_excluded_features_v1.csv`

These features must not be used as predictors in Model A and should generally be excluded from predictive models because they are targets, rating outputs, or direct BER/DEAP calculation outputs.

## Model A Success Criteria

Model A is not primarily judged by matching the full technical model's R2. Its purpose is to test whether low-information features can screen for high-priority dwellings.

Recommended future evaluation metrics:

- top-decile recall for highest `berrating` dwellings
- top-quintile recall for highest `berrating` dwellings
- top-decile recall for highest `co2rating` dwellings
- top-quintile recall for highest `co2rating` dwellings
- precision in top-risk decile
- lift versus random targeting
- ROC-AUC for top-quartile high-energy classification
- ROC-AUC for top-quartile high-CO2 classification
- MAE/RMSE/R2 as secondary metrics only

If Model A has modest R2 but strong top-risk recall or lift, it can still be successful as a screening model.

## Cost and Equity Scope

The current v2 dataset does not yet include cost or equity variables.

Therefore, the phrase "cost-effective and equitable" in the research question remains provisional until:

- SEAI retrofit cost assumptions or grant data are added, and/or
- CSO SAPS or area-level deprivation/social indicators are joined.

Recommended later choices:

- A. Keep cost/equity in the research question and add supporting datasets.
- B. Narrow the research question to "transparent and evidence-based retrofit prioritisation" if cost/equity data are not added.

## Final Recommendation

EDA v2 can proceed using `data/processed/ber_clean_existing_v2.parquet`, provided the unassigned-column count and source-log status are reviewed. EDA v2 should use the feature inventory for leakage-aware summaries and should produce temporal split counts before any modelling step.
"""
    OUTPUTS["notes"].write_text(notes, encoding="utf-8")


def main() -> None:
    """Run the full pre-EDA validation workflow."""
    ensure_output_dirs()

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Cleaned v2 dataset not found: {DATA_FILE}")
    if not FEATURE_INVENTORY_FILE.exists():
        raise FileNotFoundError(f"Feature inventory not found: {FEATURE_INVENTORY_FILE}")

    print(f"Loading cleaned v2 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    print(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")

    print(f"Loading feature inventory: {FEATURE_INVENTORY_FILE}")
    inventory = pd.read_csv(FEATURE_INVENTORY_FILE)
    if "feature_name" not in inventory.columns:
        raise ValueError("Feature inventory must include a feature_name column.")
    inventory["feature_name"] = inventory["feature_name"].astype(str).str.strip()
    inventory_lookup = get_inventory_lookup(inventory)

    dataset_checks = save_dataset_checks(df)
    inventory_audit, unassigned = save_feature_inventory_audit(df, inventory)
    leakage_counts = save_leakage_risk_counts(inventory)
    _uncertainty_summary, uncertainty_metrics = save_uncertainty_penalty_summary(df)
    year_counts = save_year_counts(df)
    _scale_by_year = save_scale_change_by_year(df)
    split_options, split_recommendation, split_recommendation_note = save_temporal_split_options(df)
    model_a = save_model_a_whitelist(df, inventory_lookup)
    model_b = save_model_b_candidates(df, inventory, inventory_lookup)
    high_leakage = save_high_leakage_exclusions(df, inventory)

    write_notes(
        df=df,
        dataset_checks=dataset_checks,
        inventory_audit=inventory_audit,
        unassigned=unassigned,
        leakage_counts=leakage_counts,
        uncertainty_metrics=uncertainty_metrics,
        year_counts=year_counts,
        split_options=split_options,
        split_recommendation=split_recommendation,
        split_recommendation_note=split_recommendation_note,
        model_a=model_a,
        model_b=model_b,
        high_leakage=high_leakage,
    )

    leakage_summary = leakage_counts[leakage_counts["audit_dimension"].eq("leakage_risk")]
    leakage_summary_text = ", ".join(f"{row.category}={int(row.count)}" for row in leakage_summary.itertuples(index=False))
    uncertainty_mean = uncertainty_metrics.get("mean", np.nan)
    uncertainty_max = uncertainty_metrics.get("max", np.nan)

    print("\nPre-EDA validation complete.")
    print(f"v2 rows: {len(df):,}")
    print(f"v2 columns: {len(df.columns):,}")
    print(f"Unassigned columns: {len(unassigned):,}")
    print(f"Leakage risk counts: {leakage_summary_text}")
    print(f"uncertainty_penalty mean: {uncertainty_mean}")
    print(f"uncertainty_penalty max: {uncertainty_max}")
    print(f"Recommended temporal split option: {split_recommendation}")
    print(f"Model A main features: {int(model_a['include_in_main_model'].eq('yes').sum()) if not model_a.empty else 0}")
    print(f"Model B candidate features: {int(model_b['include_candidate'].eq('yes').sum()) if not model_b.empty else 0}")
    print(f"High-leakage excluded features: {len(high_leakage):,}")
    print(f"Notes file: {OUTPUTS['notes']}")


if __name__ == "__main__":
    main()
