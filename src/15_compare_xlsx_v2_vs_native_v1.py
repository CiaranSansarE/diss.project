"""Compare xlsx-based cleaned v2 against native-text cleaned native_v1.

This script is a documentation and validation step only. It reads the old
xlsx-based cleaned dataset and the new native-text-based cleaned dataset,
creates comparison tables, and writes a review note. It does not modify either
dataset, rerun modelling, or run SHAP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]

XLSX_DATASET = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
NATIVE_DATASET = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"

INPUT_REFERENCE_FILES = [
    PROJECT_ROOT / "outputs" / "tables" / "native_clean_vs_xlsx_v2_summary_comparison_v1.csv",
    PROJECT_ROOT / "outputs" / "tables" / "clean_sample_summary_native_v1.csv",
    PROJECT_ROOT / "outputs" / "tables" / "cleaning_log_native_v1.csv",
    PROJECT_ROOT / "outputs" / "tables" / "feature_group_inventory_native_v1.csv",
    PROJECT_ROOT / "reports" / "notes" / "cleaning_native_v1_notes.md",
    PROJECT_ROOT / "reports" / "notes" / "native_canonical_extract_v1_notes.md",
]

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

DATASET_COMPARISON_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_dataset_comparison.csv"
YEAR_COMPARISON_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_year_comparison.csv"
ENERGY_COMPARISON_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_energy_rating_comparison.csv"
DWELLING_COMPARISON_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_dwelling_type_comparison.csv"
HEATING_COMPARISON_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_heating_fuel_comparison.csv"
TARGET_SUMMARY_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_target_summary_comparison.csv"
FEATURE_MISSINGNESS_FILE = TABLES_DIR / "xlsx_v2_vs_native_v1_model_a_feature_missingness_comparison.csv"
NOTES_FILE = NOTES_DIR / "xlsx_v2_vs_native_v1_comparison_notes.md"

NEEDED_COLUMNS = [
    "assessment_year",
    "flag_after_ber_scale_change",
    "construction_age",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "berrating",
    "co2rating",
    "groundfloorarea_sq_m",
    "energyrating",
    "dwellingtypedescr",
    "countyname",
    "construction_period",
    "ventilationmethod",
    "year_of_construction",
    "floor_area_band",
    "purposeofrating",
]

MODEL_A_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "ventilationmethod",
    "year_of_construction",
    "construction_age",
    "floor_area_band",
    "assessment_year",
    "purposeofrating",
]

TARGET_COLUMNS = ["berrating", "co2rating"]


def ensure_dirs() -> None:
    """Create output folders if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def require_inputs() -> None:
    """Validate required datasets and reference files."""
    missing = [path for path in [XLSX_DATASET, NATIVE_DATASET, *INPUT_REFERENCE_FILES] if not path.exists()]
    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required input file(s) missing:\n{missing_text}")


def parquet_column_count(path: Path) -> int:
    """Return Parquet column count without loading full data."""
    return pq.ParquetFile(path).metadata.num_columns


def parquet_available_columns(path: Path) -> list[str]:
    """Return Parquet column names."""
    parquet_file = pq.ParquetFile(path)
    return [parquet_file.schema.column(i).name for i in range(parquet_file.metadata.num_columns)]


def load_needed_columns(path: Path, dataset_name: str) -> pd.DataFrame:
    """Load only comparison columns, adding missing columns as NA."""
    available = parquet_available_columns(path)
    load_columns = [col for col in NEEDED_COLUMNS if col in available]
    print(f"Loading {dataset_name}: {path}")
    frame = pd.read_parquet(path, columns=load_columns)
    for col in NEEDED_COLUMNS:
        if col not in frame.columns:
            frame[col] = pd.NA
    return frame[NEEDED_COLUMNS]


def numeric(series: pd.Series) -> pd.Series:
    """Safely coerce values to numeric."""
    return pd.to_numeric(series, errors="coerce")


def pct(numerator: float, denominator: float) -> float:
    """Percentage helper with zero protection."""
    if denominator == 0 or pd.isna(denominator):
        return pd.NA
    return round(float(numerator) / float(denominator) * 100, 6)


def dataset_metrics(frame: pd.DataFrame, parquet_path: Path) -> dict[str, Any]:
    """Create dataset-level metrics for one cleaned dataset."""
    row_count = len(frame)
    flag_after = frame["flag_after_ber_scale_change"].fillna(False).astype(bool)
    construction_age = numeric(frame["construction_age"])
    missing_space = frame["mainspaceheatingfuel"].isna()
    missing_water = frame["mainwaterheatingfuel"].isna()
    metrics = {
        "row_count": row_count,
        "column_count": parquet_column_count(parquet_path),
        "assessment_year_min": numeric(frame["assessment_year"]).min(),
        "assessment_year_max": numeric(frame["assessment_year"]).max(),
        "post_scale_change_count": int(flag_after.sum()),
        "post_scale_change_percent": pct(int(flag_after.sum()), row_count),
        "construction_age_lt_0_count": int(construction_age.lt(0).fillna(False).sum()),
        "construction_age_lt_0_percent": pct(int(construction_age.lt(0).fillna(False).sum()), row_count),
        "missing_mainspaceheatingfuel_count": int(missing_space.sum()),
        "missing_mainspaceheatingfuel_percent": pct(int(missing_space.sum()), row_count),
        "missing_mainwaterheatingfuel_count": int(missing_water.sum()),
        "missing_mainwaterheatingfuel_percent": pct(int(missing_water.sum()), row_count),
        "mean_berrating": numeric(frame["berrating"]).mean(),
        "median_berrating": numeric(frame["berrating"]).median(),
        "mean_co2rating": numeric(frame["co2rating"]).mean(),
        "median_co2rating": numeric(frame["co2rating"]).median(),
        "mean_groundfloorarea_sq_m": numeric(frame["groundfloorarea_sq_m"]).mean(),
        "median_groundfloorarea_sq_m": numeric(frame["groundfloorarea_sq_m"]).median(),
    }
    return metrics


def create_dataset_comparison(xlsx: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """Create dataset-level comparison table."""
    xlsx_metrics = dataset_metrics(xlsx, XLSX_DATASET)
    native_metrics = dataset_metrics(native, NATIVE_DATASET)
    rows = []
    for metric in xlsx_metrics:
        xlsx_value = xlsx_metrics[metric]
        native_value = native_metrics[metric]
        try:
            diff = float(native_value) - float(xlsx_value)
            percent_difference = pct(diff, float(xlsx_value)) if float(xlsx_value) != 0 else pd.NA
        except Exception:
            diff = pd.NA
            percent_difference = pd.NA
        rows.append(
            {
                "metric": metric,
                "xlsx_v2_value": xlsx_value,
                "native_v1_value": native_value,
                "native_minus_xlsx_v2": diff,
                "percent_difference_native_vs_xlsx": percent_difference,
            }
        )
    return pd.DataFrame(rows)


def distribution_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return count and percent table for a column."""
    counts = (
        frame[column]
        .astype("string")
        .fillna("<MISSING>")
        .value_counts(dropna=False)
        .rename_axis("category")
        .reset_index(name="count")
    )
    counts["percent"] = counts["count"].div(len(frame)).mul(100).round(6)
    return counts


def compare_distribution(xlsx: pd.DataFrame, native: pd.DataFrame, column: str, category_name: str) -> pd.DataFrame:
    """Compare categorical distributions."""
    xlsx_counts = distribution_table(xlsx, column).rename(
        columns={"count": "xlsx_v2_count", "percent": "xlsx_v2_percent"}
    )
    native_counts = distribution_table(native, column).rename(
        columns={"count": "native_v1_count", "percent": "native_v1_percent"}
    )
    merged = pd.merge(xlsx_counts, native_counts, on="category", how="outer")
    merged[["xlsx_v2_count", "native_v1_count"]] = merged[["xlsx_v2_count", "native_v1_count"]].fillna(0).astype(int)
    merged[["xlsx_v2_percent", "native_v1_percent"]] = merged[["xlsx_v2_percent", "native_v1_percent"]].fillna(0.0)
    merged["difference_count"] = merged["native_v1_count"] - merged["xlsx_v2_count"]
    merged["difference_percentage_points"] = merged["native_v1_percent"] - merged["xlsx_v2_percent"]
    merged = merged.rename(columns={"category": category_name})
    return merged.sort_values("difference_count", key=lambda s: s.abs(), ascending=False)


def create_year_comparison(xlsx: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """Create assessment-year comparison."""
    year = compare_distribution(xlsx, native, "assessment_year", "assessment_year")
    year = year.rename(
        columns={
            "xlsx_v2_count": "xlsx_v2_count",
            "native_v1_count": "native_v1_count",
            "difference_count": "native_minus_xlsx",
            "difference_percentage_points": "difference_dataset_percentage_points",
        }
    )
    year["percent_difference"] = year.apply(
        lambda row: pct(row["native_minus_xlsx"], row["xlsx_v2_count"]) if row["xlsx_v2_count"] else pd.NA,
        axis=1,
    )
    return year[
        [
            "assessment_year",
            "xlsx_v2_count",
            "native_v1_count",
            "native_minus_xlsx",
            "percent_difference",
            "xlsx_v2_percent",
            "native_v1_percent",
            "difference_dataset_percentage_points",
        ]
    ].sort_values("assessment_year")


def target_summary_for(frame: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Create target distribution summary for one dataset."""
    rows = []
    for target in TARGET_COLUMNS:
        values = numeric(frame[target]).dropna()
        rows.append(
            {
                "dataset": dataset_name,
                "target": target,
                "count": int(values.count()),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std(),
                "min": values.min(),
                "p25": values.quantile(0.25),
                "p75": values.quantile(0.75),
                "p95": values.quantile(0.95),
                "p99": values.quantile(0.99),
                "max": values.max(),
                "skewness": values.skew(),
            }
        )
    return pd.DataFrame(rows)


def create_target_summary_comparison(xlsx: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """Create target summary table for both datasets."""
    return pd.concat(
        [
            target_summary_for(xlsx, "xlsx_v2"),
            target_summary_for(native, "native_v1"),
        ],
        ignore_index=True,
    )


def feature_missingness_for(frame: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Create Model A feature missingness/cardinality table for one dataset."""
    rows = []
    for feature in MODEL_A_FEATURES:
        series = frame[feature]
        missing = int(series.isna().sum())
        rows.append(
            {
                "dataset": dataset_name,
                "feature": feature,
                "missing_count": missing,
                "missing_percent": pct(missing, len(frame)),
                "unique_count": int(series.nunique(dropna=True)),
                "dtype": str(series.dtype),
            }
        )
    return pd.DataFrame(rows)


def create_feature_missingness_comparison(xlsx: pd.DataFrame, native: pd.DataFrame) -> pd.DataFrame:
    """Create Model A feature missingness/cardinality comparison."""
    return pd.concat(
        [
            feature_missingness_for(xlsx, "xlsx_v2"),
            feature_missingness_for(native, "native_v1"),
        ],
        ignore_index=True,
    )


def top_abs_changes(table: pd.DataFrame, category_col: str, value_col: str, n: int = 5) -> str:
    """Format largest absolute changes for notes."""
    if table.empty:
        return "- No comparison rows available."
    working = table.copy()
    working["_abs_change"] = working[value_col].abs()
    lines = []
    for _, row in working.sort_values("_abs_change", ascending=False).head(n).iterrows():
        lines.append(
            f"- `{row[category_col]}`: native minus xlsx = {int(row[value_col]):,}; "
            f"xlsx {row.get('xlsx_v2_percent', 0):.3f}%, native {row.get('native_v1_percent', 0):.3f}%"
        )
    return "\n".join(lines)


def top_abs_percentage_point_changes(table: pd.DataFrame, category_col: str, n: int = 5) -> str:
    """Format largest percentage-point changes for notes."""
    if table.empty:
        return "- No comparison rows available."
    working = table.copy()
    working["_abs_pp"] = working["difference_percentage_points"].abs()
    lines = []
    for _, row in working.sort_values("_abs_pp", ascending=False).head(n).iterrows():
        lines.append(
            f"- `{row[category_col]}`: {row['difference_percentage_points']:.3f} percentage points; "
            f"count difference {int(row['difference_count']):,}"
        )
    return "\n".join(lines)


def metric_value(dataset_comparison: pd.DataFrame, metric: str, dataset_col: str) -> float:
    """Extract one dataset comparison metric."""
    value = dataset_comparison.loc[dataset_comparison["metric"].eq(metric), dataset_col]
    return float(value.iloc[0])


def write_notes(
    dataset_comparison: pd.DataFrame,
    year_comparison: pd.DataFrame,
    energy_comparison: pd.DataFrame,
    dwelling_comparison: pd.DataFrame,
    heating_comparison: pd.DataFrame,
    feature_missingness: pd.DataFrame,
) -> None:
    """Write comparison notes."""
    xlsx_rows = metric_value(dataset_comparison, "row_count", "xlsx_v2_value")
    native_rows = metric_value(dataset_comparison, "row_count", "native_v1_value")
    additional_rows = metric_value(dataset_comparison, "row_count", "native_minus_xlsx_v2")
    xlsx_mean_ber = metric_value(dataset_comparison, "mean_berrating", "xlsx_v2_value")
    native_mean_ber = metric_value(dataset_comparison, "mean_berrating", "native_v1_value")
    xlsx_median_ber = metric_value(dataset_comparison, "median_berrating", "xlsx_v2_value")
    native_median_ber = metric_value(dataset_comparison, "median_berrating", "native_v1_value")
    xlsx_mean_co2 = metric_value(dataset_comparison, "mean_co2rating", "xlsx_v2_value")
    native_mean_co2 = metric_value(dataset_comparison, "mean_co2rating", "native_v1_value")
    xlsx_median_co2 = metric_value(dataset_comparison, "median_co2rating", "xlsx_v2_value")
    native_median_co2 = metric_value(dataset_comparison, "median_co2rating", "native_v1_value")
    neg_age = metric_value(dataset_comparison, "construction_age_lt_0_count", "native_v1_value")

    main_features = [
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "groundfloorarea_sq_m",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
    ]
    native_feature_rows = feature_missingness.loc[
        feature_missingness["dataset"].eq("native_v1") & feature_missingness["feature"].isin(main_features)
    ]
    missing_main = native_feature_rows[["feature", "missing_count", "missing_percent", "unique_count"]].to_dict("records")
    missing_lines = "\n".join(
        f"- `{row['feature']}`: missing {int(row['missing_count']):,} ({row['missing_percent']:.4f}%), "
        f"unique {int(row['unique_count']):,}"
        for row in missing_main
    )

    notes = f"""# XLSX V2 vs Native V1 Comparison Notes

## 1. Purpose

This comparison documents the impact of replacing the Excel-truncated source with the full native SEAI text source.

## 2. Main finding

`native_v1` contains {int(native_rows):,} cleaned rows, compared with {int(xlsx_rows):,} in `xlsx_v2`, meaning `native_v1` adds {int(additional_rows):,} cleaned records.

## 3. Why this matters

- The old xlsx-based analysis was based on a truncated source.
- Previous EDA, Model A, and SHAP outputs are now proof-of-process only.
- Final dissertation results must use `native_v1`.

## 4. Dataset-level changes

- Row count increased from {int(xlsx_rows):,} to {int(native_rows):,}.
- Mean `berrating` changed from {xlsx_mean_ber:.4f} to {native_mean_ber:.4f}; median changed from {xlsx_median_ber:.4f} to {native_median_ber:.4f}.
- Mean `co2rating` changed from {xlsx_mean_co2:.4f} to {native_mean_co2:.4f}; median changed from {xlsx_median_co2:.4f} to {native_median_co2:.4f}.
- Assessment-year coverage remains 2009-2026 in both cleaned datasets.
- Post-scale-change records increased from {int(metric_value(dataset_comparison, "post_scale_change_count", "xlsx_v2_value")):,} to {int(metric_value(dataset_comparison, "post_scale_change_count", "native_v1_value")):,}.
- Missing main space-heating fuel records in `native_v1`: {int(metric_value(dataset_comparison, "missing_mainspaceheatingfuel_count", "native_v1_value")):,}.
- Missing main water-heating fuel records in `native_v1`: {int(metric_value(dataset_comparison, "missing_mainwaterheatingfuel_count", "native_v1_value")):,}.

## 5. Distribution changes

Largest assessment-year count changes:

{top_abs_changes(year_comparison, "assessment_year", "native_minus_xlsx", 6)}

Largest energy-rating percentage-point changes:

{top_abs_percentage_point_changes(energy_comparison, "energyrating", 6)}

Largest dwelling-type percentage-point changes:

{top_abs_percentage_point_changes(dwelling_comparison, "dwellingtypedescr", 6)}

Largest main space-heating fuel percentage-point changes:

{top_abs_percentage_point_changes(heating_comparison, "mainspaceheatingfuel", 6)}

## 6. Model A readiness on native_v1

The six main Model A features exist and appear usable in `native_v1`:

{missing_lines}

`native_v1` has {int(neg_age):,} records where `construction_age < 0`. As before, these should be excluded from the Model A modelling view as a conservative quality filter, while remaining documented in the cleaned dataset.

## 7. Decision

Native v1 replaces xlsx v2 as the main working dataset for final EDA, Model A, SHAP and the technical priority score.

## 8. Next step

Rerun EDA on `native_v1`, then rerun Model A and SHAP using the same narrowed dissertation scope.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_summary(
    dataset_comparison: pd.DataFrame,
    year_comparison: pd.DataFrame,
) -> None:
    """Print terminal summary."""
    xlsx_rows = int(metric_value(dataset_comparison, "row_count", "xlsx_v2_value"))
    native_rows = int(metric_value(dataset_comparison, "row_count", "native_v1_value"))
    additional_rows = int(metric_value(dataset_comparison, "row_count", "native_minus_xlsx_v2"))
    print("\nXLSX v2 vs native v1 comparison summary")
    print(f"xlsx rows: {xlsx_rows:,}")
    print(f"native rows: {native_rows:,}")
    print(f"additional cleaned rows: {additional_rows:,}")
    print(
        "berrating mean/median xlsx -> native: "
        f"{metric_value(dataset_comparison, 'mean_berrating', 'xlsx_v2_value'):.4f} / "
        f"{metric_value(dataset_comparison, 'median_berrating', 'xlsx_v2_value'):.4f} -> "
        f"{metric_value(dataset_comparison, 'mean_berrating', 'native_v1_value'):.4f} / "
        f"{metric_value(dataset_comparison, 'median_berrating', 'native_v1_value'):.4f}"
    )
    print(
        "co2rating mean/median xlsx -> native: "
        f"{metric_value(dataset_comparison, 'mean_co2rating', 'xlsx_v2_value'):.4f} / "
        f"{metric_value(dataset_comparison, 'median_co2rating', 'xlsx_v2_value'):.4f} -> "
        f"{metric_value(dataset_comparison, 'mean_co2rating', 'native_v1_value'):.4f} / "
        f"{metric_value(dataset_comparison, 'median_co2rating', 'native_v1_value'):.4f}"
    )
    print("Largest year count differences:")
    working = year_comparison.copy()
    working["_abs"] = working["native_minus_xlsx"].abs()
    for _, row in working.sort_values("_abs", ascending=False).head(6).iterrows():
        print(f"- {row['assessment_year']}: {int(row['native_minus_xlsx']):,}")
    print("\nOutput paths:")
    for path in [
        DATASET_COMPARISON_FILE,
        YEAR_COMPARISON_FILE,
        ENERGY_COMPARISON_FILE,
        DWELLING_COMPARISON_FILE,
        HEATING_COMPARISON_FILE,
        TARGET_SUMMARY_FILE,
        FEATURE_MISSINGNESS_FILE,
        NOTES_FILE,
    ]:
        print(f"- {path}")


def main() -> None:
    """Run comparison review."""
    ensure_dirs()
    require_inputs()
    xlsx = load_needed_columns(XLSX_DATASET, "xlsx_v2")
    native = load_needed_columns(NATIVE_DATASET, "native_v1")

    dataset_comparison = create_dataset_comparison(xlsx, native)
    year_comparison = create_year_comparison(xlsx, native)
    energy_comparison = compare_distribution(xlsx, native, "energyrating", "energyrating")
    dwelling_comparison = compare_distribution(xlsx, native, "dwellingtypedescr", "dwellingtypedescr")
    heating_comparison = compare_distribution(xlsx, native, "mainspaceheatingfuel", "mainspaceheatingfuel")
    target_summary = create_target_summary_comparison(xlsx, native)
    feature_missingness = create_feature_missingness_comparison(xlsx, native)

    dataset_comparison.to_csv(DATASET_COMPARISON_FILE, index=False)
    year_comparison.to_csv(YEAR_COMPARISON_FILE, index=False)
    energy_comparison.to_csv(ENERGY_COMPARISON_FILE, index=False)
    dwelling_comparison.to_csv(DWELLING_COMPARISON_FILE, index=False)
    heating_comparison.to_csv(HEATING_COMPARISON_FILE, index=False)
    target_summary.to_csv(TARGET_SUMMARY_FILE, index=False)
    feature_missingness.to_csv(FEATURE_MISSINGNESS_FILE, index=False)
    write_notes(
        dataset_comparison,
        year_comparison,
        energy_comparison,
        dwelling_comparison,
        heating_comparison,
        feature_missingness,
    )
    print_summary(dataset_comparison, year_comparison)


if __name__ == "__main__":
    main()
