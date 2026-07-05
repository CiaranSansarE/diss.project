"""Rerun EDA on the native SEAI BER cleaned dataset.

This script creates descriptive tables, figures, and notes for the native_v1
dataset. It does not modify the cleaned parquet, train models, run SHAP, or
create a technical priority score. BER and CO2 fields are treated as modelled
BER/DEAP asset-performance outputs, not measured household energy use.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
DATASET_COMPARISON_FILE = PROJECT_ROOT / "outputs" / "tables" / "xlsx_v2_vs_native_v1_dataset_comparison.csv"
YEAR_COMPARISON_FILE = PROJECT_ROOT / "outputs" / "tables" / "xlsx_v2_vs_native_v1_year_comparison.csv"
TARGET_COMPARISON_FILE = PROJECT_ROOT / "outputs" / "tables" / "xlsx_v2_vs_native_v1_target_summary_comparison.csv"
COMPARISON_NOTES_FILE = PROJECT_ROOT / "reports" / "notes" / "xlsx_v2_vs_native_v1_comparison_notes.md"
FEATURE_INVENTORY_FILE = PROJECT_ROOT / "outputs" / "tables" / "feature_group_inventory_native_v1.csv"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"
NOTES_FILE = NOTES_DIR / "eda_native_v1_notes.md"

NUMERIC_SUMMARY_COLUMNS = [
    "berrating",
    "co2rating",
    "groundfloorarea_sq_m",
    "year_of_construction",
    "construction_age",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
    "uncertainty_penalty",
]

EDA_COLUMNS = [
    "countyname",
    "dwellingtypedescr",
    "year_of_construction",
    "typeofrating",
    "energyrating",
    "berrating",
    "co2rating",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
    "ventilationmethod",
    "purposeofrating",
    "dateofassessment_raw",
    "dateofassessment_parsed",
    "assessment_year",
    "flag_after_ber_scale_change",
    "construction_age",
    "construction_period",
    "floor_area_band",
    "uncertainty_penalty",
]

GROUPED_OUTPUTS = {
    "energyrating": "eda_by_energy_rating_native_v1.csv",
    "dwellingtypedescr": "eda_by_dwelling_type_native_v1.csv",
    "construction_period": "eda_by_construction_period_native_v1.csv",
    "floor_area_band": "eda_by_floor_area_band_native_v1.csv",
    "mainspaceheatingfuel": "eda_by_mainspaceheatingfuel_native_v1.csv",
    "mainwaterheatingfuel": "eda_by_mainwaterheatingfuel_native_v1.csv",
    "countyname": "eda_by_county_native_v1.csv",
    "ventilationmethod": "eda_by_ventilation_native_v1.csv",
    "assessment_year": "eda_by_assessment_year_native_v1.csv",
}

ORDERED_CATEGORIES = {
    "construction_period": [
        "pre_1900",
        "1900_1944",
        "1945_1978",
        "1979_1993",
        "1994_2005",
        "2006_2011",
        "2012_2020",
        "2021_plus",
    ],
    "floor_area_band": [
        "under_50",
        "50_80",
        "80_120",
        "120_180",
        "180_300",
        "300_plus",
    ],
}

GENERIC_DWELLING_TYPES = {
    "Apartment",
    "Basement Dwelling",
    "House",
    "Maisonette",
    "Missing",
}

MODEL_A_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]


def ensure_dirs() -> None:
    """Create output folders if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def require_file(path: Path) -> None:
    """Raise a clear error when a required input file is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def require_inputs() -> None:
    """Validate all required native EDA inputs."""
    for path in [
        DATA_FILE,
        DATASET_COMPARISON_FILE,
        YEAR_COMPARISON_FILE,
        TARGET_COMPARISON_FILE,
        COMPARISON_NOTES_FILE,
        FEATURE_INVENTORY_FILE,
    ]:
        require_file(path)


def percent(numerator: float, denominator: float) -> float:
    """Return a rounded percentage with zero-denominator protection."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def save_csv(df: pd.DataFrame, filename: str) -> Path:
    """Save a table to outputs/tables and return its path."""
    path = TABLES_DIR / filename
    df.to_csv(path, index=False)
    return path


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric series, or an all-missing series if absent."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def as_bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a Boolean series, or False values if the column is absent."""
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].fillna(False).astype(bool)


def clean_group_values(series: pd.Series) -> pd.Series:
    """Clean grouped values so missing groups appear explicitly in outputs."""
    return series.astype("object").where(series.notna(), "Missing")


def format_number(value: Any, digits: int = 2) -> str:
    """Format a numeric value for notes without failing on missing values."""
    if pd.isna(value):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def format_bullets(items: list[str]) -> str:
    """Format a list as markdown bullets."""
    if not items:
        return "- Not available"
    return "\n".join(f"- {item}" for item in items)


def metadata_shape(path: Path) -> tuple[int, int]:
    """Read row and column counts from parquet metadata without loading all data."""
    parquet_file = pq.ParquetFile(path)
    return parquet_file.metadata.num_rows, parquet_file.metadata.num_columns


def load_native_data() -> tuple[pd.DataFrame, int, int]:
    """Load only the EDA columns from native_v1 and return true parquet shape."""
    parquet_file = pq.ParquetFile(DATA_FILE)
    available_columns = set(parquet_file.schema_arrow.names)
    selected_columns = [column for column in EDA_COLUMNS if column in available_columns]
    missing_columns = [column for column in EDA_COLUMNS if column not in available_columns]

    if missing_columns:
        print(f"Warning: missing expected EDA columns: {missing_columns}")

    row_count, column_count = metadata_shape(DATA_FILE)
    print(f"Loading native_v1 EDA columns from: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE, columns=selected_columns)
    print(f"Loaded {len(df):,} rows, {len(df.columns):,} EDA columns from {column_count:,} total columns.")
    return df, row_count, column_count


def create_dataset_overview(df: pd.DataFrame, total_rows: int, total_columns: int) -> pd.DataFrame:
    """Create and save the dataset overview table."""
    years = as_numeric(df, "assessment_year")
    scale_flag = as_bool_series(df, "flag_after_ber_scale_change")
    age = as_numeric(df, "construction_age")
    count_2026 = int((years == 2026).sum())
    negative_age_count = int((age < 0).sum())

    overview = pd.DataFrame(
        [
            {
                "row_count": total_rows,
                "column_count": total_columns,
                "min_assessment_year": years.min(),
                "max_assessment_year": years.max(),
                "records_2026_count": count_2026,
                "records_2026_percent": percent(count_2026, total_rows),
                "post_scale_change_count": int(scale_flag.sum()),
                "post_scale_change_percent": percent(scale_flag.sum(), total_rows),
                "construction_age_negative_count": negative_age_count,
                "construction_age_negative_percent": percent(negative_age_count, total_rows),
                "mean_berrating": as_numeric(df, "berrating").mean(),
                "median_berrating": as_numeric(df, "berrating").median(),
                "mean_co2rating": as_numeric(df, "co2rating").mean(),
                "median_co2rating": as_numeric(df, "co2rating").median(),
                "mean_groundfloorarea_sq_m": as_numeric(df, "groundfloorarea_sq_m").mean(),
                "median_groundfloorarea_sq_m": as_numeric(df, "groundfloorarea_sq_m").median(),
                "missing_mainspaceheatingfuel_count": int(df["mainspaceheatingfuel"].isna().sum())
                if "mainspaceheatingfuel" in df.columns
                else np.nan,
                "missing_mainspaceheatingfuel_percent": percent(
                    df["mainspaceheatingfuel"].isna().sum() if "mainspaceheatingfuel" in df.columns else 0,
                    total_rows,
                ),
                "missing_mainwaterheatingfuel_count": int(df["mainwaterheatingfuel"].isna().sum())
                if "mainwaterheatingfuel" in df.columns
                else np.nan,
                "missing_mainwaterheatingfuel_percent": percent(
                    df["mainwaterheatingfuel"].isna().sum() if "mainwaterheatingfuel" in df.columns else 0,
                    total_rows,
                ),
            }
        ]
    )
    save_csv(overview, "eda_native_v1_dataset_overview.csv")
    return overview


def create_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create numeric summary statistics for selected variables."""
    rows: list[dict[str, Any]] = []
    for column in NUMERIC_SUMMARY_COLUMNS:
        if column not in df.columns:
            continue
        series = as_numeric(df, column)
        rows.append(
            {
                "variable": column,
                "count": int(series.count()),
                "missing": int(series.isna().sum()),
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(),
                "min": series.min(),
                "percentile_25": series.quantile(0.25),
                "percentile_75": series.quantile(0.75),
                "percentile_95": series.quantile(0.95),
                "percentile_99": series.quantile(0.99),
                "max": series.max(),
                "skewness": series.skew(),
            }
        )
    summary = pd.DataFrame(rows)
    save_csv(summary, "eda_numeric_summary_native_v1.csv")
    return summary


def caution_note(group_col: str, group_value: Any, count: int) -> str:
    """Add interpretation cautions for small or generic categories."""
    notes: list[str] = []
    if count < 500:
        notes.append("very small group; do not use for headline interpretation")
    elif count < 5000:
        notes.append("small group; interpret cautiously")

    value_text = str(group_value)
    if group_col == "dwellingtypedescr" and value_text in GENERIC_DWELLING_TYPES:
        notes.append("generic dwelling category; compare count and median before interpreting mean")

    return "; ".join(notes)


def create_group_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Create a standard grouped EDA summary table."""
    if group_col not in df.columns:
        return pd.DataFrame()

    work = pd.DataFrame(
        {
            group_col: clean_group_values(df[group_col]),
            "berrating": as_numeric(df, "berrating"),
            "co2rating": as_numeric(df, "co2rating"),
            "groundfloorarea_sq_m": as_numeric(df, "groundfloorarea_sq_m"),
            "uncertainty_penalty": as_numeric(df, "uncertainty_penalty"),
        }
    )

    grouped = (
        work.groupby(group_col, dropna=False)
        .agg(
            count=("berrating", "size"),
            mean_berrating=("berrating", "mean"),
            median_berrating=("berrating", "median"),
            berrating_percentile_25=("berrating", lambda x: x.quantile(0.25)),
            berrating_percentile_75=("berrating", lambda x: x.quantile(0.75)),
            mean_co2rating=("co2rating", "mean"),
            median_co2rating=("co2rating", "median"),
            co2rating_percentile_25=("co2rating", lambda x: x.quantile(0.25)),
            co2rating_percentile_75=("co2rating", lambda x: x.quantile(0.75)),
            mean_groundfloorarea_sq_m=("groundfloorarea_sq_m", "mean"),
            median_groundfloorarea_sq_m=("groundfloorarea_sq_m", "median"),
            mean_uncertainty_penalty=("uncertainty_penalty", "mean"),
        )
        .reset_index()
    )

    grouped["percent_of_dataset"] = grouped["count"].map(lambda value: percent(value, len(df)))
    grouped["headline_interpretation_flag"] = np.where(grouped["count"] >= 5000, "yes", "no")
    grouped["caution_note"] = [
        caution_note(group_col, row[group_col], int(row["count"])) for _, row in grouped.iterrows()
    ]

    ordered = ORDERED_CATEGORIES.get(group_col)
    if ordered:
        grouped["_sort_order"] = grouped[group_col].map({value: idx for idx, value in enumerate(ordered)})
        grouped["_sort_order"] = grouped["_sort_order"].fillna(len(ordered))
        grouped = grouped.sort_values(["_sort_order", group_col]).drop(columns="_sort_order")
    else:
        grouped = grouped.sort_values(["count", group_col], ascending=[False, True])

    return grouped


def create_all_group_summaries(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create and save all requested grouped EDA summaries."""
    grouped: dict[str, pd.DataFrame] = {}
    for group_col, filename in GROUPED_OUTPUTS.items():
        table = create_group_summary(df, group_col)
        grouped[group_col] = table
        save_csv(table, filename)
    return grouped


def create_dwelling_type_stability_check(grouped: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Create the dwelling-type stability check table."""
    dwelling = grouped.get("dwellingtypedescr", pd.DataFrame()).copy()
    if dwelling.empty:
        save_csv(dwelling, "eda_dwelling_type_stability_check_native_v1.csv")
        return dwelling

    keep_cols = [
        "dwellingtypedescr",
        "count",
        "percent_of_dataset",
        "mean_berrating",
        "median_berrating",
        "mean_co2rating",
        "median_co2rating",
        "headline_interpretation_flag",
        "caution_note",
    ]
    stability = dwelling[keep_cols].copy()
    stability["interpretation_warning"] = (
        "Small or generic categories such as Basement Dwelling, Apartment and House "
        "should not be overinterpreted unless count and median support the mean."
    )
    save_csv(stability, "eda_dwelling_type_stability_check_native_v1.csv")
    return stability


def create_negative_age_checks(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create construction-age quality check tables."""
    age = as_numeric(df, "construction_age")
    negative_age = age < 0
    check = pd.DataFrame(
        [
            {
                "check_name": "construction_age_quality",
                "construction_age_negative_count": int(negative_age.sum()),
                "construction_age_negative_percent": percent(negative_age.sum(), len(df)),
                "construction_age_missing_count": int(age.isna().sum()),
                "construction_age_missing_percent": percent(age.isna().sum(), len(df)),
                "recommendation": (
                    "Keep negative-age rows documented in cleaned data, but exclude them from the "
                    "Model A modelling view."
                ),
            }
        ]
    )
    save_csv(check, "eda_negative_construction_age_check_native_v1.csv")

    example_cols = [
        "countyname",
        "dwellingtypedescr",
        "year_of_construction",
        "assessment_year",
        "construction_age",
        "berrating",
        "co2rating",
        "groundfloorarea_sq_m",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
        "dateofassessment_raw",
    ]
    available_cols = [column for column in example_cols if column in df.columns]
    examples = df.loc[negative_age, available_cols].head(100).copy()
    save_csv(examples, "eda_negative_construction_age_examples_native_v1.csv")
    return check, examples


def create_temporal_split_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create Option B temporal split table."""
    years = as_numeric(df, "assessment_year")
    scale_flag = as_bool_series(df, "flag_after_ber_scale_change")
    age = as_numeric(df, "construction_age")
    split_masks = {
        "train": years <= 2023,
        "validation": years == 2024,
        "test": years == 2025,
        "sensitivity_holdout": years == 2026,
    }

    rows: list[dict[str, Any]] = []
    for split_name, mask in split_masks.items():
        subset = df.loc[mask].copy()
        split_years = years.loc[mask]
        split_scale = scale_flag.loc[mask]
        split_age = age.loc[mask]
        rows.append(
            {
                "split_name": split_name,
                "rule": {
                    "train": "assessment_year <= 2023",
                    "validation": "assessment_year == 2024",
                    "test": "assessment_year == 2025",
                    "sensitivity_holdout": "assessment_year == 2026",
                }[split_name],
                "row_count": len(subset),
                "percent_of_dataset": percent(len(subset), len(df)),
                "assessment_year_min": split_years.min(),
                "assessment_year_max": split_years.max(),
                "mean_berrating": as_numeric(subset, "berrating").mean(),
                "median_berrating": as_numeric(subset, "berrating").median(),
                "mean_co2rating": as_numeric(subset, "co2rating").mean(),
                "median_co2rating": as_numeric(subset, "co2rating").median(),
                "post_scale_change_count": int(split_scale.sum()),
                "post_scale_change_percent": percent(split_scale.sum(), len(subset)),
                "construction_age_negative_count": int((split_age < 0).sum()),
                "construction_age_negative_percent": percent((split_age < 0).sum(), len(subset)),
            }
        )

    split_table = pd.DataFrame(rows)
    save_csv(split_table, "eda_temporal_split_counts_option_b_native_v1.csv")
    return split_table


def top_counts_as_text(series: pd.Series, top_n: int = 10) -> str:
    """Return compact top value counts for CSV note fields."""
    counts = clean_group_values(series).value_counts(dropna=False).head(top_n)
    return "; ".join(f"{idx}: {int(value)}" for idx, value in counts.items())


def create_scale_change_check(df: pd.DataFrame) -> pd.DataFrame:
    """Create the 2026 pre/post scale-change descriptive check."""
    years = as_numeric(df, "assessment_year")
    scale_flag = as_bool_series(df, "flag_after_ber_scale_change")
    subset_2026 = df.loc[years == 2026].copy()
    if subset_2026.empty:
        table = pd.DataFrame()
        save_csv(table, "eda_2026_pre_post_scale_change_native_v1.csv")
        return table

    rows: list[dict[str, Any]] = []
    group_flags = [
        (False, "2026_pre_scale_change_or_unflagged"),
        (True, "2026_post_scale_change"),
    ]
    means: dict[str, tuple[float, float]] = {}
    for flag_value, label in group_flags:
        mask = scale_flag.loc[subset_2026.index] == flag_value
        group = subset_2026.loc[mask]
        mean_ber = as_numeric(group, "berrating").mean()
        mean_co2 = as_numeric(group, "co2rating").mean()
        means[label] = (mean_ber, mean_co2)
        rows.append(
            {
                "scale_change_group": label,
                "flag_after_ber_scale_change": flag_value,
                "row_count": len(group),
                "percent_of_2026": percent(len(group), len(subset_2026)),
                "mean_berrating": mean_ber,
                "median_berrating": as_numeric(group, "berrating").median(),
                "mean_co2rating": mean_co2,
                "median_co2rating": as_numeric(group, "co2rating").median(),
                "energyrating_distribution_top10": top_counts_as_text(group["energyrating"])
                if "energyrating" in group.columns
                else "",
            }
        )

    ber_diff = abs(means["2026_post_scale_change"][0] - means["2026_pre_scale_change_or_unflagged"][0])
    co2_diff = abs(means["2026_post_scale_change"][1] - means["2026_pre_scale_change_or_unflagged"][1])
    materiality_note = (
        "numeric targets appear materially different on a simple descriptive mean comparison"
        if ber_diff > 10 or co2_diff > 2
        else "numeric targets do not appear materially different on a simple descriptive mean comparison"
    )

    table = pd.DataFrame(rows)
    table["simple_numeric_target_difference_note"] = materiality_note
    save_csv(table, "eda_2026_pre_post_scale_change_native_v1.csv")
    return table


def create_combo_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Create a grouped summary for top-pattern tables."""
    if any(column not in df.columns for column in group_cols):
        return pd.DataFrame()

    work = pd.DataFrame({column: clean_group_values(df[column]) for column in group_cols})
    work["berrating"] = as_numeric(df, "berrating")
    work["co2rating"] = as_numeric(df, "co2rating")
    work["groundfloorarea_sq_m"] = as_numeric(df, "groundfloorarea_sq_m")

    summary = (
        work.groupby(group_cols, dropna=False)
        .agg(
            count=("co2rating", "size"),
            mean_berrating=("berrating", "mean"),
            median_berrating=("berrating", "median"),
            mean_co2rating=("co2rating", "mean"),
            median_co2rating=("co2rating", "median"),
            mean_groundfloorarea_sq_m=("groundfloorarea_sq_m", "mean"),
            median_groundfloorarea_sq_m=("groundfloorarea_sq_m", "median"),
        )
        .reset_index()
    )
    summary["percent_of_dataset"] = summary["count"].map(lambda value: percent(value, len(df)))
    return summary


def create_top_pattern_tables(df: pd.DataFrame, grouped: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Create requested top-pattern tables using headline groups."""
    outputs: dict[str, pd.DataFrame] = {}

    county = grouped.get("countyname", pd.DataFrame())
    if not county.empty:
        county_headline = county.loc[county["count"] >= 500].copy()
        outputs["county_ber"] = county_headline.sort_values("mean_berrating", ascending=False).head(20)
        outputs["county_co2"] = county_headline.sort_values("mean_co2rating", ascending=False).head(20)
    else:
        outputs["county_ber"] = pd.DataFrame()
        outputs["county_co2"] = pd.DataFrame()

    save_csv(outputs["county_ber"], "eda_top20_counties_ber_native_v1.csv")
    save_csv(outputs["county_co2"], "eda_top20_counties_co2_native_v1.csv")

    combo_specs = {
        "dwelling_fuel_co2": (
            ["dwellingtypedescr", "mainspaceheatingfuel"],
            "eda_top20_dwelling_fuel_co2_native_v1.csv",
        ),
        "period_fuel_co2": (
            ["construction_period", "mainspaceheatingfuel"],
            "eda_top20_period_fuel_co2_native_v1.csv",
        ),
        "dwelling_period_fuel_co2": (
            ["dwellingtypedescr", "construction_period", "mainspaceheatingfuel"],
            "eda_top20_dwelling_period_fuel_co2_native_v1.csv",
        ),
    }

    for key, (group_cols, filename) in combo_specs.items():
        combo = create_combo_summary(df, group_cols)
        if not combo.empty:
            combo = combo.loc[combo["count"] >= 500].sort_values("mean_co2rating", ascending=False).head(20)
        outputs[key] = combo
        save_csv(combo, filename)

    return outputs


def create_disagreement_preview(df: pd.DataFrame) -> pd.DataFrame:
    """Create BER vs CO2 descriptive disagreement preview."""
    work = pd.DataFrame(
        {
            "berrating": as_numeric(df, "berrating"),
            "co2rating": as_numeric(df, "co2rating"),
            "mainspaceheatingfuel": clean_group_values(df["mainspaceheatingfuel"])
            if "mainspaceheatingfuel" in df.columns
            else "Missing",
            "construction_period": clean_group_values(df["construction_period"])
            if "construction_period" in df.columns
            else "Missing",
            "dwellingtypedescr": clean_group_values(df["dwellingtypedescr"])
            if "dwellingtypedescr" in df.columns
            else "Missing",
        }
    )
    work["ber_percentile_rank"] = work["berrating"].rank(pct=True, method="average")
    work["co2_percentile_rank"] = work["co2rating"].rank(pct=True, method="average")
    high_ber = work["ber_percentile_rank"] >= 0.80
    high_co2 = work["co2_percentile_rank"] >= 0.80

    work["disagreement_category"] = np.select(
        [
            high_ber & ~high_co2,
            high_co2 & ~high_ber,
            high_ber & high_co2,
        ],
        [
            "high_ber_not_high_co2",
            "high_co2_not_high_ber",
            "high_both",
        ],
        default="low_both_or_middle",
    )

    rows: list[dict[str, Any]] = []
    for category, group in work.groupby("disagreement_category", dropna=False):
        rows.append(
            {
                "disagreement_category": category,
                "count": len(group),
                "percent_of_dataset": percent(len(group), len(work)),
                "mean_berrating": group["berrating"].mean(),
                "median_berrating": group["berrating"].median(),
                "mean_co2rating": group["co2rating"].mean(),
                "median_co2rating": group["co2rating"].median(),
                "top_heating_fuels": top_counts_as_text(group["mainspaceheatingfuel"], 5),
                "top_construction_periods": top_counts_as_text(group["construction_period"], 5),
                "top_dwelling_types": top_counts_as_text(group["dwellingtypedescr"], 5),
            }
        )

    table = pd.DataFrame(rows).sort_values("count", ascending=False)
    save_csv(table, "eda_ber_co2_disagreement_preview_native_v1.csv")
    return table


def save_histogram(series: pd.Series, filename: str, title: str, xlabel: str, bins: int = 60) -> None:
    """Save a simple histogram figure."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    plt.figure(figsize=(9, 5))
    plt.hist(clean, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def save_bar(
    table: pd.DataFrame,
    x_col: str,
    y_col: str,
    filename: str,
    title: str,
    top_n: int | None = None,
    min_count: int | None = None,
) -> None:
    """Save a simple bar chart from a summary table."""
    if table.empty or x_col not in table.columns or y_col not in table.columns:
        return

    plot_data = table.dropna(subset=[y_col]).copy()
    if min_count is not None and "count" in plot_data.columns:
        plot_data = plot_data.loc[plot_data["count"] >= min_count].copy()
    if top_n is not None:
        plot_data = plot_data.sort_values(y_col, ascending=False).head(top_n)
    if plot_data.empty:
        return

    plt.figure(figsize=(10, 5))
    x_values = plot_data[x_col].astype(str)
    plt.bar(x_values, plot_data[y_col])
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def save_line(table: pd.DataFrame, x_col: str, y_col: str, filename: str, title: str) -> None:
    """Save a simple line chart from a summary table."""
    if table.empty or x_col not in table.columns or y_col not in table.columns:
        return

    plot_data = table.dropna(subset=[x_col, y_col]).sort_values(x_col).copy()
    if plot_data.empty:
        return

    plt.figure(figsize=(9, 5))
    plt.plot(plot_data[x_col], plot_data[y_col], marker="o")
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def create_figures(df: pd.DataFrame, grouped: dict[str, pd.DataFrame], disagreement: pd.DataFrame) -> None:
    """Create all requested native_v1 EDA figures."""
    save_histogram(
        as_numeric(df, "berrating"),
        "eda_histogram_berrating_native_v1.png",
        "Distribution of modelled BER rating",
        "BER rating",
    )
    save_histogram(
        as_numeric(df, "co2rating"),
        "eda_histogram_co2rating_native_v1.png",
        "Distribution of modelled CO2 rating",
        "CO2 rating",
    )
    save_histogram(
        as_numeric(df, "groundfloorarea_sq_m"),
        "eda_histogram_groundfloorarea_native_v1.png",
        "Distribution of ground-floor area",
        "Ground-floor area (sq m)",
    )

    save_bar(
        grouped.get("construction_period", pd.DataFrame()),
        "construction_period",
        "mean_berrating",
        "eda_mean_berrating_by_construction_period_native_v1.png",
        "Mean BER rating by construction period",
    )
    save_bar(
        grouped.get("construction_period", pd.DataFrame()),
        "construction_period",
        "mean_co2rating",
        "eda_mean_co2rating_by_construction_period_native_v1.png",
        "Mean CO2 rating by construction period",
    )
    save_bar(
        grouped.get("mainspaceheatingfuel", pd.DataFrame()),
        "mainspaceheatingfuel",
        "mean_co2rating",
        "eda_mean_co2rating_by_mainspaceheatingfuel_native_v1.png",
        "Mean CO2 rating by main space-heating fuel",
        top_n=15,
        min_count=500,
    )
    save_bar(
        grouped.get("dwellingtypedescr", pd.DataFrame()),
        "dwellingtypedescr",
        "mean_berrating",
        "eda_mean_berrating_by_dwelling_type_native_v1.png",
        "Mean BER rating by dwelling type",
        top_n=15,
        min_count=500,
    )
    save_bar(
        grouped.get("dwellingtypedescr", pd.DataFrame()),
        "dwellingtypedescr",
        "mean_co2rating",
        "eda_mean_co2rating_by_dwelling_type_native_v1.png",
        "Mean CO2 rating by dwelling type",
        top_n=15,
        min_count=500,
    )

    year_table = grouped.get("assessment_year", pd.DataFrame())
    save_line(
        year_table,
        "assessment_year",
        "count",
        "eda_row_count_by_assessment_year_native_v1.png",
        "Row count by assessment year",
    )
    save_line(
        year_table,
        "assessment_year",
        "mean_berrating",
        "eda_mean_berrating_by_assessment_year_native_v1.png",
        "Mean BER rating by assessment year",
    )
    save_line(
        year_table,
        "assessment_year",
        "mean_co2rating",
        "eda_mean_co2rating_by_assessment_year_native_v1.png",
        "Mean CO2 rating by assessment year",
    )

    save_bar(
        disagreement.sort_values("count", ascending=False),
        "disagreement_category",
        "count",
        "eda_ber_co2_disagreement_preview_native_v1.png",
        "BER and CO2 top-20-percent disagreement categories",
    )


def top_names(
    summary: pd.DataFrame,
    group_col: str,
    value_col: str,
    n: int = 5,
    min_count: int = 500,
) -> list[str]:
    """Return formatted top category names from a summary table."""
    if summary.empty or group_col not in summary.columns or value_col not in summary.columns:
        return []
    selected = summary.dropna(subset=[value_col]).copy()
    if "count" in selected.columns:
        selected = selected.loc[selected["count"] >= min_count].copy()
    selected = selected.sort_values(value_col, ascending=False).head(n)
    return [f"{row[group_col]} ({row[value_col]:.2f}, n={int(row['count']):,})" for _, row in selected.iterrows()]


def split_summary_lines(split_table: pd.DataFrame) -> list[str]:
    """Return formatted split-count note lines."""
    if split_table.empty:
        return []
    return [
        f"{row['split_name']}: {int(row['row_count']):,} rows ({row['percent_of_dataset']:.2f}%)"
        for _, row in split_table.iterrows()
    ]


def model_a_readiness(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise availability of the six main Model A features."""
    rows: list[dict[str, Any]] = []
    for feature in MODEL_A_FEATURES:
        if feature not in df.columns:
            rows.append(
                {
                    "feature_name": feature,
                    "present": "no",
                    "missing_count": np.nan,
                    "missing_percent": np.nan,
                    "unique_value_count": np.nan,
                }
            )
            continue

        series = df[feature]
        rows.append(
            {
                "feature_name": feature,
                "present": "yes",
                "missing_count": int(series.isna().sum()),
                "missing_percent": percent(series.isna().sum(), len(df)),
                "unique_value_count": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def create_notes(
    overview: pd.DataFrame,
    numeric_summary: pd.DataFrame,
    grouped: dict[str, pd.DataFrame],
    split_table: pd.DataFrame,
    scale_check: pd.DataFrame,
    disagreement: pd.DataFrame,
    model_a_table: pd.DataFrame,
) -> None:
    """Write native_v1 EDA notes from generated output tables."""
    row = overview.iloc[0]
    numeric_lookup = numeric_summary.set_index("variable").to_dict(orient="index") if not numeric_summary.empty else {}
    berrating_skew = numeric_lookup.get("berrating", {}).get("skewness", np.nan)
    co2rating_skew = numeric_lookup.get("co2rating", {}).get("skewness", np.nan)

    period = grouped.get("construction_period", pd.DataFrame())
    fuel = grouped.get("mainspaceheatingfuel", pd.DataFrame())
    dwelling = grouped.get("dwellingtypedescr", pd.DataFrame())
    county = grouped.get("countyname", pd.DataFrame())

    model_a_lines = [
        f"{r['feature_name']}: {r['missing_count']:,} missing ({r['missing_percent']:.4f}%), "
        f"{r['unique_value_count']:,} unique values"
        for _, r in model_a_table.iterrows()
        if r["present"] == "yes"
    ]

    scale_lines = []
    if not scale_check.empty:
        for _, scale_row in scale_check.iterrows():
            scale_lines.append(
                f"{scale_row['scale_change_group']}: {int(scale_row['row_count']):,} rows, "
                f"mean BER {format_number(scale_row['mean_berrating'])}, "
                f"mean CO2 {format_number(scale_row['mean_co2rating'])}"
            )
        scale_note = str(scale_check["simple_numeric_target_difference_note"].iloc[0])
    else:
        scale_note = "No 2026 records were available for this check."

    disagreement_lines = [
        f"{r['disagreement_category']}: {int(r['count']):,} rows ({r['percent_of_dataset']:.2f}%)"
        for _, r in disagreement.iterrows()
    ]

    notes = f"""# EDA Native V1 Notes

## 1. Purpose

This reruns EDA on the full native SEAI text-source dataset after the Excel truncation issue was discovered. The previous xlsx-based EDA, Model A and SHAP results are now proof-of-process only.

## 2. Dataset used

- Dataset: `data/processed/ber_clean_existing_native_v1.parquet`
- Rows: {int(row['row_count']):,}
- Columns: {int(row['column_count']):,}
- Assessment-year range: {int(row['min_assessment_year'])}-{int(row['max_assessment_year'])}
- Post-scale-change records: {int(row['post_scale_change_count']):,} ({row['post_scale_change_percent']:.6f}%)
- `construction_age < 0` records: {int(row['construction_age_negative_count']):,} ({row['construction_age_negative_percent']:.6f}%)

BER and CO2 are modelled BER/DEAP asset-performance outputs, not measured household energy use.

## 3. Why Previous EDA Is Provisional

The previous EDA used an Excel-truncated source with fewer rows. Native_v1 replaces xlsx_v2 as the main working dataset for final EDA, Model A, SHAP and the later technical priority score.

## 4. Target Distribution

- Mean `berrating`: {format_number(row['mean_berrating'], 4)}
- Median `berrating`: {format_number(row['median_berrating'], 4)}
- Skewness `berrating`: {format_number(berrating_skew, 4)}
- Mean `co2rating`: {format_number(row['mean_co2rating'], 4)}
- Median `co2rating`: {format_number(row['median_co2rating'], 4)}
- Skewness `co2rating`: {format_number(co2rating_skew, 4)}

The means remain above the medians, showing right-tailed modelled energy and emissions distributions. Ranking and top-risk screening metrics therefore remain appropriate for Model A.

## 5. Construction-Period Findings

Highest mean `berrating` construction periods:

{format_bullets(top_names(period, 'construction_period', 'mean_berrating'))}

Highest mean `co2rating` construction periods:

{format_bullets(top_names(period, 'construction_period', 'mean_co2rating'))}

The older-period pattern is intuitive and useful as mechanism validation, while still reflecting modelled BER inputs rather than measured energy behaviour.

## 6. Heating-Fuel Findings

Main space-heating fuel categories with the highest mean modelled CO2:

{format_bullets(top_names(fuel, 'mainspaceheatingfuel', 'mean_co2rating'))}

These are BER/DEAP emissions patterns and should be described as modelled asset-performance evidence.

## 7. Dwelling-Type Findings

Dwelling types with the highest mean `berrating`:

{format_bullets(top_names(dwelling, 'dwellingtypedescr', 'mean_berrating'))}

Dwelling types with the highest mean `co2rating`:

{format_bullets(top_names(dwelling, 'dwellingtypedescr', 'mean_co2rating'))}

Small or generic categories such as Basement Dwelling, Apartment and House should not be overinterpreted unless count and median support the mean.

## 8. County Findings

Top counties by mean `berrating`:

{format_bullets(top_names(county, 'countyname', 'mean_berrating'))}

Top counties by mean `co2rating`:

{format_bullets(top_names(county, 'countyname', 'mean_co2rating'))}

County results are descriptive. They may reflect dwelling mix, heating fuel, construction age, floor area, assessment timing and sample composition.

## 9. Temporal Split

Option B split counts:

{format_bullets(split_summary_lines(split_table))}

This remains viable because the dataset has substantial train, validation and test periods, while 2026 can be held out for sensitivity around the BER display-scale change.

## 10. 2026 Scale-Change Check

{format_bullets(scale_lines)}

Simple comparison note: {scale_note}

## 11. BER vs CO2 Disagreement Preview

Disagreement category counts:

{format_bullets(disagreement_lines)}

The presence of records that are high BER but not high CO2, and high CO2 but not high BER, supports creating a combined BER/CO2 technical priority score later rather than simply sorting by BER.

## 12. Model A Readiness

The six main Model A features are available and usable:

{format_bullets(model_a_lines)}

The native_v1 dataset contains {int(row['construction_age_negative_count']):,} records where `construction_age < 0`. These remain documented in the cleaned dataset but should be excluded from the Model A modelling view.

## 13. Next Step

Rerun Model A on native_v1 using the same restricted low-information feature set and updated metrics reporting, including realised test prevalence, precision@10, precision@20, recall@10, recall@20, PR-AUC and ROC-AUC.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_terminal_summary(
    overview: pd.DataFrame,
    grouped: dict[str, pd.DataFrame],
    split_table: pd.DataFrame,
    disagreement: pd.DataFrame,
) -> None:
    """Print the requested terminal summary."""
    row = overview.iloc[0]
    print("\nNative v1 EDA complete.")
    print(f"native_v1 rows: {int(row['row_count']):,}")
    print(
        "BER mean/median: "
        f"{float(row['mean_berrating']):.4f} / {float(row['median_berrating']):.4f}"
    )
    print(
        "CO2 mean/median: "
        f"{float(row['mean_co2rating']):.4f} / {float(row['median_co2rating']):.4f}"
    )

    print("\nTop construction periods by mean BER:")
    for item in top_names(grouped.get("construction_period", pd.DataFrame()), "construction_period", "mean_berrating"):
        print(f"- {item}")

    print("\nTop heating fuels by mean CO2:")
    for item in top_names(grouped.get("mainspaceheatingfuel", pd.DataFrame()), "mainspaceheatingfuel", "mean_co2rating"):
        print(f"- {item}")

    print("\nOption B split counts:")
    for line in split_summary_lines(split_table):
        print(f"- {line}")

    print("\nBER/CO2 disagreement category counts:")
    for _, disagreement_row in disagreement.iterrows():
        print(
            f"- {disagreement_row['disagreement_category']}: "
            f"{int(disagreement_row['count']):,} ({disagreement_row['percent_of_dataset']:.2f}%)"
        )

    print(f"\nNotes path: {NOTES_FILE}")


def main() -> None:
    """Run the native_v1 EDA workflow."""
    ensure_dirs()
    require_inputs()

    df, total_rows, total_columns = load_native_data()

    overview = create_dataset_overview(df, total_rows, total_columns)
    numeric_summary = create_numeric_summary(df)
    grouped = create_all_group_summaries(df)
    create_dwelling_type_stability_check(grouped)
    create_negative_age_checks(df)
    split_table = create_temporal_split_table(df)
    scale_check = create_scale_change_check(df)
    create_top_pattern_tables(df, grouped)
    disagreement = create_disagreement_preview(df)
    create_figures(df, grouped, disagreement)
    model_a_table = model_a_readiness(df)
    create_notes(overview, numeric_summary, grouped, split_table, scale_check, disagreement, model_a_table)
    print_terminal_summary(overview, grouped, split_table, disagreement)


if __name__ == "__main__":
    main()
