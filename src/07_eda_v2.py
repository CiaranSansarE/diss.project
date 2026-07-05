"""Create EDA v2 outputs for the cleaned BER dataset.

This script creates descriptive tables, figures, and notes for the MSc
dissertation workflow. It does not modify the raw Excel workbook, canonical
Parquet extract, or cleaned v2 Parquet file, and it does not build any machine
learning models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
FEATURE_INVENTORY_FILE = PROJECT_ROOT / "outputs" / "tables" / "feature_group_inventory_v2.csv"
MODEL_A_WHITELIST_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_restricted_feature_whitelist_v1.csv"
HIGH_LEAKAGE_FILE = PROJECT_ROOT / "outputs" / "tables" / "high_leakage_excluded_features_v1.csv"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"
NOTES_FILE = NOTES_DIR / "eda_v2_notes.md"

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

GROUPED_OUTPUTS = {
    "energyrating": "eda_by_energy_rating_v2.csv",
    "dwellingtypedescr": "eda_by_dwelling_type_v2.csv",
    "construction_period": "eda_by_construction_period_v2.csv",
    "floor_area_band": "eda_by_floor_area_band_v2.csv",
    "mainspaceheatingfuel": "eda_by_mainspaceheatingfuel_v2.csv",
    "mainwaterheatingfuel": "eda_by_mainwaterheatingfuel_v2.csv",
    "countyname": "eda_by_county_v2.csv",
    "ventilationmethod": "eda_by_ventilation_v2.csv",
    "assessment_year": "eda_by_assessment_year_v2.csv",
}

COMBO_OUTPUTS = [
    (
        ["dwellingtypedescr", "mainspaceheatingfuel"],
        "mean_co2rating",
        "eda_combo_dwelling_fuel_co2_v2.csv",
    ),
    (
        ["construction_period", "mainspaceheatingfuel"],
        "mean_co2rating",
        "eda_combo_period_fuel_co2_v2.csv",
    ),
    (
        ["dwellingtypedescr", "construction_period"],
        "mean_berrating",
        "eda_combo_dwelling_period_ber_v2.csv",
    ),
    (
        ["countyname", "mainspaceheatingfuel"],
        "mean_co2rating",
        "eda_combo_county_fuel_co2_v2.csv",
    ),
    (
        ["dwellingtypedescr", "construction_period", "mainspaceheatingfuel"],
        "mean_co2rating",
        "eda_combo_dwelling_period_fuel_co2_v2.csv",
    ),
]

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


def ensure_dirs() -> None:
    """Create output folders if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def percent(numerator: float, denominator: float) -> float:
    """Return a rounded percentage with zero-denominator protection."""
    if denominator == 0:
        return 0.0
    return round((float(numerator) / float(denominator)) * 100, 6)


def require_file(path: Path) -> None:
    """Raise a clear error when a required input is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a numeric series, or an all-missing series if absent."""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def as_bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a Boolean series, or False if the column is absent."""
    if column not in df.columns:
        return pd.Series(False, index=df.index)
    return df[column].fillna(False).astype(bool)


def clean_group_values(series: pd.Series) -> pd.Series:
    """Clean grouped values for stable CSV output."""
    return series.astype("object").where(series.notna(), "Missing")


def save_csv(df: pd.DataFrame, filename: str | Path) -> Path:
    """Save a table to the outputs/tables folder unless an absolute path is provided."""
    path = filename if isinstance(filename, Path) else TABLES_DIR / filename
    df.to_csv(path, index=False)
    return path


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cleaned v2 and the feature-control tables."""
    require_file(DATA_FILE)
    require_file(FEATURE_INVENTORY_FILE)
    require_file(MODEL_A_WHITELIST_FILE)
    require_file(HIGH_LEAKAGE_FILE)

    print(f"Loading cleaned v2 dataset: {DATA_FILE}")
    df = pd.read_parquet(DATA_FILE)
    print(f"Loaded {len(df):,} rows and {len(df.columns):,} columns.")

    feature_inventory = pd.read_csv(FEATURE_INVENTORY_FILE)
    model_a_whitelist = pd.read_csv(MODEL_A_WHITELIST_FILE)
    high_leakage = pd.read_csv(HIGH_LEAKAGE_FILE)
    return df, feature_inventory, model_a_whitelist, high_leakage


def create_dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Create the EDA dataset overview table."""
    row_count, column_count = df.shape
    scale_flag = as_bool_series(df, "flag_after_ber_scale_change")
    uncertainty = as_numeric(df, "uncertainty_penalty")
    overview = pd.DataFrame(
        [
            {
                "row_count": row_count,
                "column_count": column_count,
                "min_assessment_year": as_numeric(df, "assessment_year").min(),
                "max_assessment_year": as_numeric(df, "assessment_year").max(),
                "post_scale_change_count": int(scale_flag.sum()),
                "post_scale_change_percent": percent(scale_flag.sum(), row_count),
                "mean_berrating": as_numeric(df, "berrating").mean(),
                "median_berrating": as_numeric(df, "berrating").median(),
                "mean_co2rating": as_numeric(df, "co2rating").mean(),
                "median_co2rating": as_numeric(df, "co2rating").median(),
                "mean_floor_area": as_numeric(df, "groundfloorarea_sq_m").mean(),
                "median_floor_area": as_numeric(df, "groundfloorarea_sq_m").median(),
                "mean_uncertainty_penalty": uncertainty.mean(),
                "max_uncertainty_penalty": uncertainty.max(),
            }
        ]
    )
    save_csv(overview, "eda_v2_dataset_overview.csv")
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
                "standard_deviation": series.std(),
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
    save_csv(summary, "eda_numeric_summary_v2.csv")
    return summary


def create_group_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Create a standard grouped summary table."""
    if group_col not in df.columns:
        return pd.DataFrame(
            columns=[
                group_col,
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
                "mean_groundfloorarea_sq_m",
                "mean_uncertainty_penalty",
            ]
        )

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
            mean_uncertainty_penalty=("uncertainty_penalty", "mean"),
        )
        .reset_index()
    )
    grouped["percent_of_dataset"] = grouped["count"].map(lambda count: percent(count, len(df)))
    columns = [
        group_col,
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
        "mean_groundfloorarea_sq_m",
        "mean_uncertainty_penalty",
    ]
    grouped = grouped[columns]

    if group_col in ORDERED_CATEGORIES:
        order = {value: index for index, value in enumerate(ORDERED_CATEGORIES[group_col])}
        grouped["_sort_order"] = grouped[group_col].map(order).fillna(999)
        grouped = grouped.sort_values(["_sort_order", group_col]).drop(columns="_sort_order")
    elif group_col == "assessment_year":
        grouped = grouped.sort_values(group_col)
    else:
        grouped = grouped.sort_values("count", ascending=False)
    return grouped


def create_all_group_summaries(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create and save all requested grouped summaries."""
    results: dict[str, pd.DataFrame] = {}
    for group_col, filename in GROUPED_OUTPUTS.items():
        summary = create_group_summary(df, group_col)
        save_csv(summary, filename)
        results[group_col] = summary
    return results


def create_combo_summary(df: pd.DataFrame, group_cols: list[str], min_count: int = 500) -> pd.DataFrame:
    """Create a combination summary with a minimum-count filter."""
    missing_cols = [column for column in group_cols if column not in df.columns]
    if missing_cols:
        return pd.DataFrame()

    work = pd.DataFrame({column: clean_group_values(df[column]) for column in group_cols})
    work["berrating"] = as_numeric(df, "berrating")
    work["co2rating"] = as_numeric(df, "co2rating")
    work["groundfloorarea_sq_m"] = as_numeric(df, "groundfloorarea_sq_m")
    work["uncertainty_penalty"] = as_numeric(df, "uncertainty_penalty")

    combo = (
        work.groupby(group_cols, dropna=False)
        .agg(
            count=("berrating", "size"),
            percent_of_dataset=("berrating", lambda x: percent(len(x), len(df))),
            mean_berrating=("berrating", "mean"),
            median_berrating=("berrating", "median"),
            mean_co2rating=("co2rating", "mean"),
            median_co2rating=("co2rating", "median"),
            mean_groundfloorarea_sq_m=("groundfloorarea_sq_m", "mean"),
            mean_uncertainty_penalty=("uncertainty_penalty", "mean"),
        )
        .reset_index()
    )
    return combo[combo["count"] >= min_count].copy()


def create_combo_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create combination tables and save requested top-20 pattern tables."""
    combo_results: dict[str, pd.DataFrame] = {}
    for group_cols, sort_col, filename in COMBO_OUTPUTS:
        combo = create_combo_summary(df, group_cols)
        if not combo.empty:
            combo = combo.sort_values(sort_col, ascending=False)
        save_csv(combo, filename)
        combo_results[filename] = combo

    county_summary = create_group_summary(df, "countyname")
    save_csv(county_summary.sort_values("mean_berrating", ascending=False).head(20), "eda_top20_counties_ber_v2.csv")
    save_csv(county_summary.sort_values("mean_co2rating", ascending=False).head(20), "eda_top20_counties_co2_v2.csv")

    top20_map = {
        "eda_combo_dwelling_fuel_co2_v2.csv": "eda_top20_dwelling_fuel_co2_v2.csv",
        "eda_combo_period_fuel_co2_v2.csv": "eda_top20_period_fuel_co2_v2.csv",
        "eda_combo_dwelling_period_fuel_co2_v2.csv": "eda_top20_dwelling_period_fuel_co2_v2.csv",
    }
    for combo_filename, top20_filename in top20_map.items():
        combo = combo_results.get(combo_filename, pd.DataFrame())
        save_csv(combo.sort_values("mean_co2rating", ascending=False).head(20), top20_filename)
    return combo_results


def create_temporal_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create Option B split counts and year-by-year scale-change table."""
    years = as_numeric(df, "assessment_year")
    scale_flag = as_bool_series(df, "flag_after_ber_scale_change")
    split_masks = {
        "train": years <= 2023,
        "validation": years == 2024,
        "test": years == 2025,
        "sensitivity_holdout": years == 2026,
    }

    split_rows: list[dict[str, Any]] = []
    for split_name, mask in split_masks.items():
        mask = mask.fillna(False)
        split_df = df.loc[mask]
        split_scale_count = int(scale_flag.loc[mask].sum())
        split_rows.append(
            {
                "split_name": split_name,
                "rule": {
                    "train": "assessment_year <= 2023",
                    "validation": "assessment_year == 2024",
                    "test": "assessment_year == 2025",
                    "sensitivity_holdout": "assessment_year == 2026",
                }[split_name],
                "row_count": len(split_df),
                "percent_of_dataset": percent(len(split_df), len(df)),
                "min_assessment_year": as_numeric(split_df, "assessment_year").min() if len(split_df) else np.nan,
                "max_assessment_year": as_numeric(split_df, "assessment_year").max() if len(split_df) else np.nan,
                "mean_berrating": as_numeric(split_df, "berrating").mean() if len(split_df) else np.nan,
                "median_berrating": as_numeric(split_df, "berrating").median() if len(split_df) else np.nan,
                "mean_co2rating": as_numeric(split_df, "co2rating").mean() if len(split_df) else np.nan,
                "median_co2rating": as_numeric(split_df, "co2rating").median() if len(split_df) else np.nan,
                "flag_after_ber_scale_change_count": split_scale_count,
                "flag_after_ber_scale_change_percent": percent(split_scale_count, len(split_df)),
            }
        )
    split_table = pd.DataFrame(split_rows)
    save_csv(split_table, "eda_temporal_split_counts_option_b_v2.csv")

    year_work = pd.DataFrame(
        {
            "assessment_year": years,
            "berrating": as_numeric(df, "berrating"),
            "co2rating": as_numeric(df, "co2rating"),
            "flag_after_ber_scale_change": scale_flag,
        }
    )
    year_table = (
        year_work.groupby("assessment_year", dropna=False)
        .agg(
            row_count=("assessment_year", "size"),
            mean_berrating=("berrating", "mean"),
            median_berrating=("berrating", "median"),
            mean_co2rating=("co2rating", "mean"),
            median_co2rating=("co2rating", "median"),
            flag_after_ber_scale_change_count=("flag_after_ber_scale_change", "sum"),
        )
        .reset_index()
        .sort_values("assessment_year")
    )
    year_table["percent_of_dataset"] = year_table["row_count"].map(lambda count: percent(count, len(df)))
    year_table["percent_of_year_flag_after_ber_scale_change"] = year_table.apply(
        lambda row: percent(row["flag_after_ber_scale_change_count"], row["row_count"]), axis=1
    )
    year_table = year_table[
        [
            "assessment_year",
            "row_count",
            "percent_of_dataset",
            "mean_berrating",
            "median_berrating",
            "mean_co2rating",
            "median_co2rating",
            "flag_after_ber_scale_change_count",
            "percent_of_year_flag_after_ber_scale_change",
        ]
    ]
    save_csv(year_table, "eda_year_counts_with_scale_change_v2.csv")
    return split_table, year_table


def create_uncertainty_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create uncertainty-penalty distribution and grouped outcome summaries."""
    if "uncertainty_penalty" not in df.columns:
        distribution = pd.DataFrame(columns=["uncertainty_penalty", "count", "percent_of_dataset"])
        by_penalty = pd.DataFrame()
    else:
        penalty = as_numeric(df, "uncertainty_penalty")
        distribution = penalty.value_counts(dropna=False).reset_index()
        distribution.columns = ["uncertainty_penalty", "count"]
        distribution["percent_of_dataset"] = distribution["count"].map(lambda count: percent(count, len(df)))
        distribution = distribution.sort_values("uncertainty_penalty")

        work = pd.DataFrame(
            {
                "uncertainty_penalty": penalty,
                "berrating": as_numeric(df, "berrating"),
                "co2rating": as_numeric(df, "co2rating"),
                "groundfloorarea_sq_m": as_numeric(df, "groundfloorarea_sq_m"),
            }
        )
        by_penalty = (
            work.groupby("uncertainty_penalty", dropna=False)
            .agg(
                row_count=("uncertainty_penalty", "size"),
                mean_berrating=("berrating", "mean"),
                median_berrating=("berrating", "median"),
                mean_co2rating=("co2rating", "mean"),
                median_co2rating=("co2rating", "median"),
                mean_groundfloorarea_sq_m=("groundfloorarea_sq_m", "mean"),
            )
            .reset_index()
        )
        by_penalty["percent_of_dataset"] = by_penalty["row_count"].map(lambda count: percent(count, len(df)))

    save_csv(distribution, "eda_uncertainty_penalty_distribution_v2.csv")
    save_csv(by_penalty, "eda_by_uncertainty_penalty_v2.csv")
    return distribution, by_penalty


def create_model_a_feature_tables(df: pd.DataFrame, model_a_whitelist: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create Model A missingness and cardinality checks."""
    main_features = model_a_whitelist.loc[
        model_a_whitelist["include_in_main_model"].astype(str).str.lower().eq("yes"), "feature_name"
    ].astype(str)
    rows: list[dict[str, Any]] = []
    cardinality_rows: list[dict[str, Any]] = []
    type_lookup = model_a_whitelist.set_index("feature_name")["feature_type"].to_dict()

    for feature in main_features:
        if feature not in df.columns:
            rows.append(
                {
                    "feature_name": feature,
                    "missing_count": np.nan,
                    "missing_percent": np.nan,
                    "feature_type": type_lookup.get(feature, "unknown"),
                    "status": "missing_from_cleaned_v2",
                }
            )
            cardinality_rows.append(
                {
                    "feature_name": feature,
                    "unique_value_count": np.nan,
                    "feature_type": type_lookup.get(feature, "unknown"),
                    "status": "missing_from_cleaned_v2",
                }
            )
            continue

        missing_count = int(df[feature].isna().sum())
        rows.append(
            {
                "feature_name": feature,
                "missing_count": missing_count,
                "missing_percent": percent(missing_count, len(df)),
                "feature_type": type_lookup.get(feature, "unknown"),
                "status": "present",
            }
        )
        cardinality_rows.append(
            {
                "feature_name": feature,
                "unique_value_count": int(df[feature].nunique(dropna=True)),
                "feature_type": type_lookup.get(feature, "unknown"),
                "status": "present",
            }
        )

    missingness = pd.DataFrame(rows)
    cardinality = pd.DataFrame(cardinality_rows)
    save_csv(missingness, "eda_model_a_feature_missingness_v2.csv")
    save_csv(cardinality, "eda_model_a_feature_cardinality_v2.csv")
    return missingness, cardinality


def create_high_leakage_present_table(df: pd.DataFrame, high_leakage: pd.DataFrame) -> pd.DataFrame:
    """Confirm high-leakage features present in v2 and predictor warning."""
    rows: list[dict[str, Any]] = []
    for _, row in high_leakage.iterrows():
        feature = str(row["feature_name"])
        rows.append(
            {
                "feature_name": feature,
                "present_in_cleaned_v2": "yes" if feature in df.columns else "no",
                "should_not_be_used_as_predictor": "yes",
                "leakage_type": row.get("leakage_type", ""),
                "reason_excluded": row.get("reason_excluded", ""),
                "note": row.get("note", ""),
            }
        )
    present = pd.DataFrame(rows)
    save_csv(present, "eda_high_leakage_features_present_v2.csv")
    return present


def save_figure(filename: str) -> None:
    """Save the current matplotlib figure with readable layout."""
    path = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_histogram(df: pd.DataFrame, column: str, filename: str, title: str, bins: int = 50) -> None:
    """Plot a histogram for a numeric column."""
    if column not in df.columns:
        return
    values = as_numeric(df, column).dropna()
    if values.empty:
        return
    plt.figure(figsize=(9, 5))
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Count")
    save_figure(filename)


def top_categories(summary: pd.DataFrame, group_col: str, sort_col: str, max_categories: int = 15) -> pd.DataFrame:
    """Select categories for readable bar charts."""
    if summary.empty or group_col not in summary.columns or sort_col not in summary.columns:
        return pd.DataFrame()
    selected = summary.dropna(subset=[sort_col]).copy()
    if group_col in ORDERED_CATEGORIES:
        return selected.head(max_categories)
    return selected.sort_values("count", ascending=False).head(max_categories).sort_values(sort_col, ascending=False)


def plot_bar(summary: pd.DataFrame, group_col: str, value_col: str, filename: str, title: str, max_categories: int = 15) -> None:
    """Plot a bar chart from a grouped summary table."""
    selected = top_categories(summary, group_col, value_col, max_categories=max_categories)
    if selected.empty:
        return
    labels = selected[group_col].astype(str)
    values = selected[value_col]
    plt.figure(figsize=(10, 6))
    plt.bar(labels, values)
    plt.title(title)
    plt.xlabel(group_col)
    plt.ylabel(value_col)
    plt.xticks(rotation=45, ha="right")
    save_figure(filename)


def plot_boxplot(df: pd.DataFrame, group_col: str, value_col: str, filename: str, title: str, max_categories: int = 10) -> None:
    """Plot a category boxplot, keeping labels readable."""
    if group_col not in df.columns or value_col not in df.columns:
        return
    counts = clean_group_values(df[group_col]).value_counts().head(max_categories)
    labels = list(counts.index)
    data: list[np.ndarray] = []
    for label in labels:
        values = as_numeric(df.loc[clean_group_values(df[group_col]) == label], value_col).dropna().to_numpy()
        data.append(values)
    if not data:
        return
    plt.figure(figsize=(11, 6))
    plt.boxplot(data, tick_labels=[str(label) for label in labels], showfliers=False)
    plt.title(title)
    plt.xlabel(group_col)
    plt.ylabel(value_col)
    plt.xticks(rotation=45, ha="right")
    save_figure(filename)


def plot_line(summary: pd.DataFrame, x_col: str, y_col: str, filename: str, title: str) -> None:
    """Plot a simple time-trend line."""
    if summary.empty or x_col not in summary.columns or y_col not in summary.columns:
        return
    selected = summary.dropna(subset=[x_col, y_col]).sort_values(x_col)
    if selected.empty:
        return
    plt.figure(figsize=(9, 5))
    plt.plot(selected[x_col], selected[y_col], marker="o")
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    save_figure(filename)


def create_figures(df: pd.DataFrame, grouped: dict[str, pd.DataFrame], year_table: pd.DataFrame) -> None:
    """Create all requested matplotlib figures."""
    plot_histogram(df, "berrating", "histogram_berrating_v2.png", "Distribution of BER rating")
    plot_histogram(df, "co2rating", "histogram_co2rating_v2.png", "Distribution of CO2 rating")
    plot_histogram(df, "groundfloorarea_sq_m", "histogram_groundfloorarea_v2.png", "Distribution of floor area")
    plot_histogram(df, "uncertainty_penalty", "histogram_uncertainty_penalty_v2.png", "Distribution of uncertainty penalty", bins=10)

    dwelling = grouped.get("dwellingtypedescr", pd.DataFrame())
    period = grouped.get("construction_period", pd.DataFrame())
    fuel = grouped.get("mainspaceheatingfuel", pd.DataFrame())
    floor_band = grouped.get("floor_area_band", pd.DataFrame())

    plot_bar(dwelling, "dwellingtypedescr", "mean_berrating", "bar_mean_berrating_by_dwelling_type_v2.png", "Mean BER rating by dwelling type")
    plot_bar(dwelling, "dwellingtypedescr", "mean_co2rating", "bar_mean_co2rating_by_dwelling_type_v2.png", "Mean CO2 rating by dwelling type")
    plot_bar(period, "construction_period", "mean_berrating", "bar_mean_berrating_by_construction_period_v2.png", "Mean BER rating by construction period")
    plot_bar(period, "construction_period", "mean_co2rating", "bar_mean_co2rating_by_construction_period_v2.png", "Mean CO2 rating by construction period")
    plot_bar(fuel, "mainspaceheatingfuel", "mean_co2rating", "bar_mean_co2rating_by_mainspaceheatingfuel_v2.png", "Mean CO2 rating by main space-heating fuel")
    plot_bar(floor_band, "floor_area_band", "mean_berrating", "bar_mean_berrating_by_floor_area_band_v2.png", "Mean BER rating by floor area band")
    plot_bar(floor_band, "floor_area_band", "mean_co2rating", "bar_mean_co2rating_by_floor_area_band_v2.png", "Mean CO2 rating by floor area band")

    plot_boxplot(df, "dwellingtypedescr", "berrating", "boxplot_berrating_by_dwelling_type_v2.png", "BER rating by dwelling type")
    plot_boxplot(df, "mainspaceheatingfuel", "co2rating", "boxplot_co2rating_by_mainspaceheatingfuel_v2.png", "CO2 rating by main space-heating fuel")
    plot_boxplot(df, "construction_period", "berrating", "boxplot_berrating_by_construction_period_v2.png", "BER rating by construction period")

    plot_line(year_table, "assessment_year", "mean_berrating", "line_mean_berrating_by_assessment_year_v2.png", "Mean BER rating by assessment year")
    plot_line(year_table, "assessment_year", "mean_co2rating", "line_mean_co2rating_by_assessment_year_v2.png", "Mean CO2 rating by assessment year")
    plot_line(year_table, "assessment_year", "row_count", "line_row_count_by_assessment_year_v2.png", "Row count by assessment year")


def top_names(summary: pd.DataFrame, group_col: str, value_col: str, n: int = 5, ascending: bool = False) -> list[str]:
    """Return formatted top/bottom category names from a summary table."""
    if summary.empty or group_col not in summary.columns or value_col not in summary.columns:
        return []
    selected = summary.dropna(subset=[value_col]).sort_values(value_col, ascending=ascending).head(n)
    return [f"{row[group_col]} ({row[value_col]:.2f})" for _, row in selected.iterrows()]


def split_summary_lines(split_table: pd.DataFrame) -> list[str]:
    """Return formatted split-count notes."""
    if split_table.empty:
        return []
    return [
        f"{row['split_name']}: {int(row['row_count']):,} rows ({row['percent_of_dataset']:.2f}%)"
        for _, row in split_table.iterrows()
    ]


def create_notes(
    df: pd.DataFrame,
    overview: pd.DataFrame,
    numeric_summary: pd.DataFrame,
    grouped: dict[str, pd.DataFrame],
    split_table: pd.DataFrame,
    year_table: pd.DataFrame,
    model_a_missing: pd.DataFrame,
    model_a_cardinality: pd.DataFrame,
) -> None:
    """Write EDA v2 notes from the generated tables."""
    row = overview.iloc[0]
    numeric_lookup = numeric_summary.set_index("variable").to_dict(orient="index") if not numeric_summary.empty else {}
    berrating_skew = numeric_lookup.get("berrating", {}).get("skewness", np.nan)
    co2rating_skew = numeric_lookup.get("co2rating", {}).get("skewness", np.nan)
    floor_skew = numeric_lookup.get("groundfloorarea_sq_m", {}).get("skewness", np.nan)

    dwelling = grouped.get("dwellingtypedescr", pd.DataFrame())
    period = grouped.get("construction_period", pd.DataFrame())
    fuel = grouped.get("mainspaceheatingfuel", pd.DataFrame())
    county = grouped.get("countyname", pd.DataFrame())

    scale_count = int(row["post_scale_change_count"])
    scale_percent = float(row["post_scale_change_percent"])
    count_2026 = int((as_numeric(df, "assessment_year") == 2026).sum()) if "assessment_year" in df.columns else 0
    percent_2026 = percent(count_2026, len(df))

    missing_lines = []
    for _, missing_row in model_a_missing.iterrows():
        missing_lines.append(
            f"{missing_row['feature_name']}: {int(missing_row['missing_count']) if pd.notna(missing_row['missing_count']) else 'missing'} missing "
            f"({missing_row['missing_percent'] if pd.notna(missing_row['missing_percent']) else 'n/a'}%)"
        )
    cardinality_lines = []
    for _, card_row in model_a_cardinality.iterrows():
        cardinality_lines.append(f"{card_row['feature_name']}: {card_row['unique_value_count']} unique values")

    notes = f"""# EDA V2 Notes

## Dataset used

EDA v2 uses `data/processed/ber_clean_existing_v2.parquet`.

## Scope reminder

`berrating` and `co2rating` are modelled BER/DEAP asset-performance outputs, not measured household energy use. Results should be described as BER-based technical evidence for retrofit prioritisation, not as actual household energy consumption, actual retrofit savings, cost-effectiveness, or equity.

`energyrating` is a descriptive BER class only. It should not be used as a predictor.

## Key dataset facts

- Rows: {int(row['row_count']):,}
- Columns: {int(row['column_count']):,}
- Assessment-year range: {int(row['min_assessment_year'])}-{int(row['max_assessment_year'])}
- Post-scale-change records: {scale_count:,} ({scale_percent:.6f}%)
- 2026 records: {count_2026:,} ({percent_2026:.6f}%)
- Mean `berrating`: {row['mean_berrating']:.4f}
- Median `berrating`: {row['median_berrating']:.4f}
- Mean `co2rating`: {row['mean_co2rating']:.4f}
- Median `co2rating`: {row['median_co2rating']:.4f}

## Target distribution observations

`berrating` and `co2rating` both have means above their medians, which indicates remaining right tails in the cleaned dataset. Skewness is {berrating_skew:.4f} for `berrating` and {co2rating_skew:.4f} for `co2rating`. Floor area skewness is {floor_skew:.4f}.

The remaining right tails mean later modelling should consider target transformations, robust metrics, or ranking-oriented evaluation. For Model A, top-risk recall and lift may be more relevant than R2 alone.

## Dwelling type patterns

Highest mean `berrating` dwelling types:

{format_bullets(top_names(dwelling, 'dwellingtypedescr', 'mean_berrating'))}

Lowest mean `berrating` dwelling types:

{format_bullets(top_names(dwelling, 'dwellingtypedescr', 'mean_berrating', ascending=True))}

Highest mean `co2rating` dwelling types:

{format_bullets(top_names(dwelling, 'dwellingtypedescr', 'mean_co2rating'))}

## Construction period patterns

Highest mean `berrating` construction periods:

{format_bullets(top_names(period, 'construction_period', 'mean_berrating'))}

Lowest mean `berrating` construction periods:

{format_bullets(top_names(period, 'construction_period', 'mean_berrating', ascending=True))}

Highest mean `co2rating` construction periods:

{format_bullets(top_names(period, 'construction_period', 'mean_co2rating'))}

## Heating fuel patterns

Main space-heating fuel categories associated with the highest mean `co2rating`:

{format_bullets(top_names(fuel, 'mainspaceheatingfuel', 'mean_co2rating'))}

These are BER-based emissions patterns. They should not be interpreted as household emissions behaviour without measured-use data.

## County patterns

Top counties by mean `berrating`:

{format_bullets(top_names(county, 'countyname', 'mean_berrating'))}

Top counties by mean `co2rating`:

{format_bullets(top_names(county, 'countyname', 'mean_co2rating'))}

County comparisons may reflect dwelling mix, heating fuel, construction age, floor area, assessment timing, and sample composition. They should not be interpreted as purely geographic effects before modelling controls are applied.

## Temporal split

Option B is used as the provisional split:

{format_bullets(split_summary_lines(split_table))}

This split looks viable for EDA and later modelling because 2025 can serve as the main test year while 2026 is kept as a sensitivity/holdout period.

## BER 2026 scale-change

The cleaned v2 dataset contains {count_2026:,} records from 2026 and {scale_count:,} records after the 24 May 2026 BER display-scale change.

Because post-scale-change records are concentrated in 2026, the current recommendation is to treat 2026 as a sensitivity/holdout period unless the supervisor advises otherwise.

## Model A feature readiness

Model A restricted-feature missingness:

{format_bullets(missing_lines)}

Model A restricted-feature cardinality:

{format_bullets(cardinality_lines)}

Model A features appear ready for EDA review, with any high-cardinality or missingness issues to be handled during modelling preparation.

## Leakage warning

High-leakage features should not be used as predictors. This includes `energyrating`, `berrating`, `co2rating`, `epc`, `cpc`, delivered-energy components, primary-energy components, and CO2 output components. They are targets, rating outputs, or direct BER/DEAP calculation outputs.

## Next steps after EDA

1. Interpret EDA findings.
2. Finalise Model A feature whitelist.
3. Finalise target transformation/ranking strategy.
4. Build Model A screening model.
5. Build Model B explanatory model later.
6. Then proceed to SHAP, clustering, and the technical priority score.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def format_bullets(items: list[str]) -> str:
    """Format a list as markdown bullets."""
    if not items:
        return "- Not available"
    return "\n".join(f"- {item}" for item in items)


def print_final_summary(
    df: pd.DataFrame,
    grouped: dict[str, pd.DataFrame],
    split_table: pd.DataFrame,
) -> None:
    """Print the requested final terminal summary."""
    print("\nEDA v2 complete.")
    print(f"Row count: {len(df):,}")
    print(f"Column count: {len(df.columns):,}")

    print("\nTop 5 dwelling types by mean berrating:")
    for item in top_names(grouped.get("dwellingtypedescr", pd.DataFrame()), "dwellingtypedescr", "mean_berrating"):
        print(f"- {item}")

    print("\nTop 5 construction periods by mean berrating:")
    for item in top_names(grouped.get("construction_period", pd.DataFrame()), "construction_period", "mean_berrating"):
        print(f"- {item}")

    print("\nTop 5 mainspaceheatingfuel categories by mean co2rating:")
    for item in top_names(grouped.get("mainspaceheatingfuel", pd.DataFrame()), "mainspaceheatingfuel", "mean_co2rating"):
        print(f"- {item}")

    print("\nOption B split counts:")
    for line in split_summary_lines(split_table):
        print(f"- {line}")

    print(f"\nNotes file: {NOTES_FILE}")


def main() -> None:
    """Run EDA v2."""
    ensure_dirs()
    df, _feature_inventory, model_a_whitelist, high_leakage = load_inputs()

    row_count = len(df)
    column_count = len(df.columns)
    years = as_numeric(df, "assessment_year")
    scale_flag = as_bool_series(df, "flag_after_ber_scale_change")
    count_2026 = int((years == 2026).sum())
    uncertainty_gt_zero = int((as_numeric(df, "uncertainty_penalty") > 0).sum())

    print(f"Row count: {row_count:,}")
    print(f"Column count: {column_count:,}")
    print(f"Assessment year min: {years.min()}")
    print(f"Assessment year max: {years.max()}")
    print(f"Post-scale-change records: {int(scale_flag.sum()):,} ({percent(scale_flag.sum(), row_count):.6f}%)")
    print(f"2026 records: {count_2026:,} ({percent(count_2026, row_count):.6f}%)")
    print(f"uncertainty_penalty > 0: {uncertainty_gt_zero:,} ({percent(uncertainty_gt_zero, row_count):.6f}%)")

    overview = create_dataset_overview(df)
    numeric_summary = create_numeric_summary(df)
    grouped = create_all_group_summaries(df)
    create_combo_tables(df)
    split_table, year_table = create_temporal_tables(df)
    create_uncertainty_tables(df)
    model_a_missing, model_a_cardinality = create_model_a_feature_tables(df, model_a_whitelist)
    create_high_leakage_present_table(df, high_leakage)
    create_figures(df, grouped, year_table)
    create_notes(df, overview, numeric_summary, grouped, split_table, year_table, model_a_missing, model_a_cardinality)
    print_final_summary(df, grouped, split_table)


if __name__ == "__main__":
    main()
