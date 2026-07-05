"""County-level summaries for the native_v1 technical priority score.

This is a descriptive spatial extension only. It does not modify source data,
retrain models, rerun SHAP, or change the existing priority score. The outputs
summarise assessed BER records by county/postal district and should not be
interpreted as final policy allocation or exact homes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCORED_FILE = PROJECT_ROOT / "data" / "processed" / "ber_priority_score_native_v1.parquet"
REQUIRED_NOTES = [
    PROJECT_ROOT / "reports" / "notes" / "priority_score_native_v1_notes.md",
    PROJECT_ROOT / "reports" / "notes" / "ber_co2_disagreement_native_v1_notes.md",
    PROJECT_ROOT / "reports" / "notes" / "final_analysis_review_native_v1.md",
]

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

EXPECTED_ROWS = 1_151_242
MIN_RECORDS_FOR_SHARE_RANKINGS = 2_000
TOP_N = 15

REQUIRED_COLUMNS = [
    "row_id_original",
    "canonical_row_id",
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "berrating",
    "co2rating",
    "r_ber",
    "r_co2",
    "priority_score",
    "priority_band",
]

OUTPUT_TABLES = {
    "mapping_audit": TABLES_DIR / "county_name_mapping_audit_native_v1.csv",
    "county_summary": TABLES_DIR / "county_priority_summary_native_v1.csv",
    "map_ready": TABLES_DIR / "county_priority_map_ready_native_v1.csv",
    "top_p1_count": TABLES_DIR / "top_counties_by_p1_count_native_v1.csv",
    "top_p1_share": TABLES_DIR / "top_counties_by_p1_share_native_v1.csv",
    "top_mean_score": TABLES_DIR / "top_counties_by_mean_priority_score_native_v1.csv",
    "top_p1_solid": TABLES_DIR / "top_counties_by_p1_solid_fuel_count_native_v1.csv",
    "top_p1_oil": TABLES_DIR / "top_counties_by_p1_oil_count_native_v1.csv",
    "dublin_postal": TABLES_DIR / "dublin_postal_district_priority_summary_native_v1.csv",
    "disagreement": TABLES_DIR / "county_ber_co2_disagreement_summary_native_v1.csv",
    "top_high_co2_only_share": TABLES_DIR / "top_counties_by_high_co2_not_high_ber_share_native_v1.csv",
    "top_high_ber_only_share": TABLES_DIR / "top_counties_by_high_ber_not_high_co2_share_native_v1.csv",
}

OUTPUT_FIGURES = {
    "top_p1_count": FIGURES_DIR / "top_counties_by_p1_count_native_v1.png",
    "top_p1_share": FIGURES_DIR / "top_counties_by_p1_share_native_v1.png",
    "top_mean_score": FIGURES_DIR / "top_counties_by_mean_priority_score_native_v1.png",
    "top_high_co2_only_share": FIGURES_DIR / "top_counties_by_high_co2_not_high_ber_share_native_v1.png",
    "dublin_p1_share": FIGURES_DIR / "dublin_postal_district_p1_share_native_v1.png",
    "map_p1_share": FIGURES_DIR / "county_map_p1_share_native_v1.png",
    "map_p1_count": FIGURES_DIR / "county_map_p1_count_native_v1.png",
    "map_mean_score": FIGURES_DIR / "county_map_mean_priority_score_native_v1.png",
}

NOTES_FILE = NOTES_DIR / "county_priority_mapping_native_v1_notes.md"

MAP_SEARCH_DIRS = [
    PROJECT_ROOT / "data" / "external",
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "data" / "spatial",
    PROJECT_ROOT / "data" / "gis",
]
MAP_EXTENSIONS = {".shp", ".geojson", ".json", ".gpkg"}

EXPECTED_COUNTIES = {
    "Carlow",
    "Cavan",
    "Clare",
    "Cork",
    "Donegal",
    "Dublin",
    "Galway",
    "Kerry",
    "Kildare",
    "Kilkenny",
    "Laois",
    "Leitrim",
    "Limerick",
    "Longford",
    "Louth",
    "Mayo",
    "Meath",
    "Monaghan",
    "Offaly",
    "Roscommon",
    "Sligo",
    "Tipperary",
    "Waterford",
    "Westmeath",
    "Wexford",
    "Wicklow",
}


def ensure_dirs() -> None:
    """Create output directories if needed."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def stop(message: str) -> None:
    """Stop with a clear terminal message."""
    raise SystemExit(f"STOPPED: {message}")


def require_inputs() -> None:
    """Validate required input files."""
    required = [SCORED_FILE] + REQUIRED_NOTES
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        stop("Missing required input files:\n" + "\n".join(missing))


def check_no_overwrite(include_dublin_figure: bool, include_map_figures: bool) -> None:
    """Refuse to overwrite any of this script's expected outputs."""
    paths = list(OUTPUT_TABLES.values()) + [NOTES_FILE]
    paths.extend(
        path
        for key, path in OUTPUT_FIGURES.items()
        if key != "dublin_p1_share" and not key.startswith("map_")
    )
    if include_dublin_figure:
        paths.append(OUTPUT_FIGURES["dublin_p1_share"])
    if include_map_figures:
        paths.extend(
            [
                OUTPUT_FIGURES["map_p1_share"],
                OUTPUT_FIGURES["map_p1_count"],
                OUTPUT_FIGURES["map_mean_score"],
            ]
        )

    existing = [str(path) for path in paths if path.exists()]
    if existing:
        stop(
            "Output files already exist. To avoid overwriting, move or rename these files first:\n"
            + "\n".join(existing)
        )


def as_numeric(df: pd.DataFrame, column: str) -> pd.Series:
    """Safely coerce a column to numeric."""
    return pd.to_numeric(df[column], errors="coerce")


def share(count: float, denominator: float) -> float:
    """Return a share in 0-1 units."""
    if denominator == 0 or pd.isna(denominator):
        return np.nan
    return float(count) / float(denominator)


def percent(count: float, denominator: float) -> float:
    """Return a percentage with zero-denominator protection."""
    if denominator == 0 or pd.isna(denominator):
        return 0.0
    return float(count) / float(denominator) * 100.0


def safe_text(series: pd.Series) -> pd.Series:
    """Return stripped text with a Missing label."""
    return series.astype("object").where(series.notna(), "Missing").astype(str).str.strip()


def load_and_validate() -> pd.DataFrame:
    """Load the scored dataset and run hard validation checks."""
    print(f"Loading scored dataset: {SCORED_FILE}")
    df = pd.read_parquet(SCORED_FILE, columns=REQUIRED_COLUMNS).copy()

    if len(df) != EXPECTED_ROWS:
        stop(f"Row count {len(df):,} does not match expected {EXPECTED_ROWS:,}.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        stop("Missing required columns: " + ", ".join(missing_columns))

    bands = set(df["priority_band"].dropna().astype(str).unique())
    expected_bands = {"P1", "P2", "P3", "P4", "P5"}
    if bands != expected_bands:
        stop(f"priority_band values are {sorted(bands)}, expected P1-P5 exactly.")

    means = df.groupby("priority_band", observed=False)["priority_score"].mean()
    if not (means["P1"] > means["P2"] > means["P3"] > means["P4"] > means["P5"]):
        stop("P1 does not appear to be the highest-priority band by mean priority_score.")

    for column in ["berrating", "co2rating", "priority_score", "r_ber", "r_co2"]:
        df[column] = as_numeric(df, column)
        if df[column].isna().any():
            stop(f"Column {column} contains missing/non-numeric values in the scored dataset.")

    df["priority_band"] = df["priority_band"].astype(str)
    df["countyname_original"] = safe_text(df["countyname"])
    return df


def is_dublin_postal_district(value: str) -> bool:
    """Identify Dublin postal districts such as Dublin 1, Dublin 6W, Dublin 24."""
    return bool(re.fullmatch(r"Dublin\s+\d+[A-Za-z]?", value.strip(), flags=re.IGNORECASE))


def clean_county_for_map(value: str) -> tuple[str, str, bool]:
    """Map SEAI county/postal values to county names for national mapping."""
    raw = value.strip()
    raw_lower = raw.lower()

    if raw == "" or raw_lower == "missing":
        return "Missing", "missing_or_blank", True

    if is_dublin_postal_district(raw):
        return "Dublin", "dublin_postal_district_aggregated_to_dublin", False

    city_to_county = {
        "cork city": "Cork",
        "galway city": "Galway",
        "limerick city": "Limerick",
        "waterford city": "Waterford",
    }
    if raw_lower in city_to_county:
        return city_to_county[raw_lower], "city_value_aggregated_to_county", False

    if raw_lower in {"co. dublin", "county dublin"}:
        return "Dublin", "dublin_county_value_cleaned", False

    cleaned = re.sub(r"^(Co\.|County)\s+", "", raw, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    unusual = cleaned not in EXPECTED_COUNTIES
    rule = "county_prefix_removed" if cleaned != raw else "already_clean_or_nonstandard"
    return cleaned, rule, unusual


def add_county_mapping(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create county mapping fields and an audit table."""
    mapping_rows: list[dict[str, Any]] = []
    mapped_counties: list[str] = []
    mapping_rules: list[str] = []
    unusual_flags: list[bool] = []

    for value in df["countyname_original"]:
        mapped, rule, unusual = clean_county_for_map(value)
        mapped_counties.append(mapped)
        mapping_rules.append(rule)
        unusual_flags.append(unusual)

    df = df.copy()
    df["county_for_national_map"] = mapped_counties
    df["county_or_postal_district"] = np.where(
        df["countyname_original"].map(is_dublin_postal_district),
        df["countyname_original"],
        df["county_for_national_map"],
    )
    df["county_mapping_rule"] = mapping_rules
    df["county_mapping_unusual_flag"] = unusual_flags

    grouped = (
        df.groupby(["countyname_original", "county_for_national_map", "county_or_postal_district", "county_mapping_rule", "county_mapping_unusual_flag"], dropna=False)
        .size()
        .reset_index(name="record_count")
        .sort_values(["county_mapping_unusual_flag", "county_for_national_map", "countyname_original"], ascending=[False, True, True])
    )
    grouped["audit_note"] = np.where(
        grouped["county_mapping_unusual_flag"],
        "Unmapped or unusual value retained after cleaning; review before map join.",
        "Mapped using deterministic county/postal rules.",
    )
    mapping_rows.extend(grouped.to_dict(orient="records"))
    audit = pd.DataFrame(mapping_rows)
    return df, audit


def add_helper_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Add period, fuel and BER-vs-CO2 disagreement helper fields."""
    df = df.copy()
    period = safe_text(df["construction_period"]).str.lower()
    fuel = safe_text(df["mainspaceheatingfuel"]).str.lower()

    df["is_p1"] = df["priority_band"].eq("P1")
    df["is_p2"] = df["priority_band"].eq("P2")
    df["is_p3"] = df["priority_band"].eq("P3")
    df["is_p4"] = df["priority_band"].eq("P4")
    df["is_p5"] = df["priority_band"].eq("P5")

    df["is_pre_1900"] = period.eq("pre_1900")
    df["is_1900_1944"] = period.eq("1900_1944")
    df["is_1945_1978"] = period.eq("1945_1978")
    df["is_pre_1945"] = df["is_pre_1900"] | df["is_1900_1944"]
    df["is_pre_1978"] = df["is_pre_1945"] | df["is_1945_1978"]

    df["is_heating_oil"] = fuel.str.contains("heating oil|oil", regex=True, na=False)
    df["is_solid_fuel"] = fuel.str.contains("solid|coal|peat|wood|biomass|smokeless|anthracite", regex=True, na=False)
    df["is_electricity"] = fuel.str.contains("electric", regex=True, na=False)
    df["is_mains_gas"] = fuel.str.contains("mains gas", regex=True, na=False)

    df["high_ber"] = df["r_ber"].ge(0.80)
    df["high_co2"] = df["r_co2"].ge(0.80)
    df["ber_co2_disagreement_category"] = np.select(
        [
            df["high_ber"] & df["high_co2"],
            df["high_ber"] & ~df["high_co2"],
            ~df["high_ber"] & df["high_co2"],
        ],
        ["high_both", "high_ber_not_high_co2", "high_co2_not_high_ber"],
        default="low_both_or_middle",
    )
    return df


def county_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create the primary county priority summary."""
    rows: list[dict[str, Any]] = []
    for county, group in df.groupby("county_for_national_map", dropna=False):
        total = len(group)
        p1 = group.loc[group["is_p1"]]
        p1_count = len(p1)
        row = {
            "county_for_national_map": county,
            "total_assessed_records": total,
            "p1_count": p1_count,
            "p1_share": share(p1_count, total),
            "p2_count": int(group["is_p2"].sum()),
            "p3_count": int(group["is_p3"].sum()),
            "p4_count": int(group["is_p4"].sum()),
            "p5_count": int(group["is_p5"].sum()),
            "mean_priority_score": group["priority_score"].mean(),
            "median_priority_score": group["priority_score"].median(),
            "mean_berrating": group["berrating"].mean(),
            "median_berrating": group["berrating"].median(),
            "mean_co2rating": group["co2rating"].mean(),
            "median_co2rating": group["co2rating"].median(),
            "mean_groundfloorarea_sq_m": group["groundfloorarea_sq_m"].mean(),
            "median_groundfloorarea_sq_m": group["groundfloorarea_sq_m"].median(),
            "share_pre_1900": group["is_pre_1900"].mean(),
            "share_1900_1944": group["is_1900_1944"].mean(),
            "share_1945_1978": group["is_1945_1978"].mean(),
            "share_pre_1945": group["is_pre_1945"].mean(),
            "share_pre_1978": group["is_pre_1978"].mean(),
            "share_heating_oil": group["is_heating_oil"].mean(),
            "share_solid_fuel": group["is_solid_fuel"].mean(),
            "share_electricity": group["is_electricity"].mean(),
            "share_mains_gas": group["is_mains_gas"].mean(),
            "p1_heating_oil_count": int(p1["is_heating_oil"].sum()),
            "p1_solid_fuel_count": int(p1["is_solid_fuel"].sum()),
            "p1_electricity_count": int(p1["is_electricity"].sum()),
            "p1_mains_gas_count": int(p1["is_mains_gas"].sum()),
            "share_p1_heating_oil": p1["is_heating_oil"].mean() if p1_count else np.nan,
            "share_p1_solid_fuel": p1["is_solid_fuel"].mean() if p1_count else np.nan,
            "share_p1_electricity": p1["is_electricity"].mean() if p1_count else np.nan,
            "share_p1_mains_gas": p1["is_mains_gas"].mean() if p1_count else np.nan,
        }
        rows.append(row)

    return pd.DataFrame(rows).sort_values("county_for_national_map").reset_index(drop=True)


def map_ready_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Create the requested map-ready county CSV."""
    columns = [
        "county_for_national_map",
        "total_assessed_records",
        "p1_count",
        "p1_share",
        "mean_priority_score",
        "median_priority_score",
        "mean_berrating",
        "mean_co2rating",
        "share_pre_1978",
        "share_heating_oil",
        "share_solid_fuel",
        "share_p1_heating_oil",
        "share_p1_solid_fuel",
    ]
    return summary[columns].copy()


def top_rankings(summary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create top-15 county ranking tables."""
    share_eligible = summary.loc[summary["total_assessed_records"].ge(MIN_RECORDS_FOR_SHARE_RANKINGS)]
    return {
        "top_p1_count": summary.sort_values(["p1_count", "p1_share"], ascending=False).head(TOP_N),
        "top_p1_share": share_eligible.sort_values(["p1_share", "p1_count"], ascending=False).head(TOP_N),
        "top_mean_score": summary.sort_values(["mean_priority_score", "p1_share"], ascending=False).head(TOP_N),
        "top_p1_solid": summary.sort_values(["p1_solid_fuel_count", "p1_count"], ascending=False).head(TOP_N),
        "top_p1_oil": summary.sort_values(["p1_heating_oil_count", "p1_count"], ascending=False).head(TOP_N),
    }


def dublin_postal_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create Dublin postal district summary where postal values exist."""
    postal = df.loc[df["countyname_original"].map(is_dublin_postal_district)].copy()
    if postal.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for district, group in postal.groupby("countyname_original", dropna=False):
        total = len(group)
        p1_count = int(group["is_p1"].sum())
        rows.append(
            {
                "countyname_original": district,
                "total_assessed_records": total,
                "p1_count": p1_count,
                "p1_share": share(p1_count, total),
                "mean_priority_score": group["priority_score"].mean(),
                "mean_berrating": group["berrating"].mean(),
                "mean_co2rating": group["co2rating"].mean(),
                "share_pre_1978": group["is_pre_1978"].mean(),
                "share_heating_oil": group["is_heating_oil"].mean(),
                "share_solid_fuel": group["is_solid_fuel"].mean(),
                "share_electricity": group["is_electricity"].mean(),
                "share_mains_gas": group["is_mains_gas"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values(["p1_share", "p1_count"], ascending=False).reset_index(drop=True)


def disagreement_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise BER-vs-CO2 high-priority disagreement by county."""
    categories = ["high_both", "high_ber_not_high_co2", "high_co2_not_high_ber", "low_both_or_middle"]
    rows: list[dict[str, Any]] = []
    for county, group in df.groupby("county_for_national_map", dropna=False):
        total = len(group)
        counts = group["ber_co2_disagreement_category"].value_counts(dropna=False)
        row = {
            "county_for_national_map": county,
            "total_assessed_records": total,
        }
        for category in categories:
            count = int(counts.get(category, 0))
            row[f"{category}_count"] = count
            row[f"{category}_share"] = share(count, total)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("county_for_national_map").reset_index(drop=True)


def disagreement_rankings(disagreement: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create high-CO2-only and high-BER-only county share ranking tables."""
    eligible = disagreement.loc[disagreement["total_assessed_records"].ge(MIN_RECORDS_FOR_SHARE_RANKINGS)]
    top_co2_only = eligible.sort_values(
        ["high_co2_not_high_ber_share", "high_co2_not_high_ber_count"],
        ascending=False,
    ).head(TOP_N)
    top_ber_only = eligible.sort_values(
        ["high_ber_not_high_co2_share", "high_ber_not_high_co2_count"],
        ascending=False,
    ).head(TOP_N)
    return top_co2_only, top_ber_only


def save_table(df: pd.DataFrame, path: Path) -> None:
    """Save a table without overwriting checks because pre-flight already ran."""
    df.to_csv(path, index=False)


def barh_figure(df: pd.DataFrame, label_col: str, value_col: str, title: str, xlabel: str, path: Path) -> None:
    """Create a simple horizontal bar chart using matplotlib defaults."""
    plot_df = df[[label_col, value_col]].dropna().copy()
    plot_df = plot_df.sort_values(value_col, ascending=True)
    plt.figure(figsize=(9, max(4, len(plot_df) * 0.35)))
    plt.barh(plot_df[label_col].astype(str), plot_df[value_col])
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def create_figures(
    rankings: dict[str, pd.DataFrame],
    top_co2_only: pd.DataFrame,
    dublin_summary: pd.DataFrame,
) -> None:
    """Create simple horizontal bar figures."""
    barh_figure(
        rankings["top_p1_count"],
        "county_for_national_map",
        "p1_count",
        "Top counties by P1 assessed BER record count",
        "P1 assessed BER records",
        OUTPUT_FIGURES["top_p1_count"],
    )
    barh_figure(
        rankings["top_p1_share"],
        "county_for_national_map",
        "p1_share",
        "Top counties by P1 share of assessed BER records",
        "P1 share",
        OUTPUT_FIGURES["top_p1_share"],
    )
    barh_figure(
        rankings["top_mean_score"],
        "county_for_national_map",
        "mean_priority_score",
        "Top counties by mean technical priority score",
        "Mean priority score",
        OUTPUT_FIGURES["top_mean_score"],
    )
    barh_figure(
        top_co2_only,
        "county_for_national_map",
        "high_co2_not_high_ber_share",
        "Top counties by high-CO2-not-high-BER share",
        "Share of assessed BER records",
        OUTPUT_FIGURES["top_high_co2_only_share"],
    )
    if not dublin_summary.empty:
        barh_figure(
            dublin_summary.head(TOP_N),
            "countyname_original",
            "p1_share",
            "Dublin postal districts by P1 share",
            "P1 share",
            OUTPUT_FIGURES["dublin_p1_share"],
        )


def find_boundary_files() -> list[Path]:
    """Find local spatial boundary candidates without downloading anything."""
    candidates: list[Path] = []
    for folder in MAP_SEARCH_DIRS:
        if not folder.exists():
            continue
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in MAP_EXTENSIONS:
                candidates.append(path)
    return candidates


def normalise_map_join_name(value: Any) -> str:
    """Normalise possible boundary names for county joins."""
    text = str(value).strip()
    text = re.sub(r"^(Co\.|County)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+County$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^City and County of\s+", "", text, flags=re.IGNORECASE)
    text = text.replace("Dún Laoghaire-Rathdown", "Dublin")
    text = text.replace("Fingal", "Dublin")
    text = text.replace("South Dublin", "Dublin")
    return re.sub(r"\s+", " ", text).strip().lower()


def choose_join_column(geo_df: Any, summary: pd.DataFrame) -> str | None:
    """Choose the best string column in a boundary file for joining to counties."""
    wanted = {normalise_map_join_name(value) for value in summary["county_for_national_map"]}
    best_col = None
    best_matches = 0
    object_columns = [column for column in geo_df.columns if str(geo_df[column].dtype) in {"object", "string"}]
    for column in object_columns:
        values = {normalise_map_join_name(value) for value in geo_df[column].dropna().unique()}
        matches = len(wanted.intersection(values))
        if matches > best_matches:
            best_matches = matches
            best_col = column
    return best_col if best_matches >= 10 else None


def create_optional_maps(summary: pd.DataFrame) -> tuple[bool, str]:
    """Create choropleths if a local boundary file and geopandas are available."""
    boundary_files = find_boundary_files()
    if not boundary_files:
        return False, "No boundary file found under data/external, data/raw, data/spatial, or data/gis."

    try:
        import geopandas as gpd  # type: ignore
    except ModuleNotFoundError:
        return False, "Boundary file found, but geopandas is not installed; map-ready CSV was produced instead."

    summary_join = summary.copy()
    summary_join["_join_name"] = summary_join["county_for_national_map"].map(normalise_map_join_name)

    for boundary_file in boundary_files:
        try:
            geo_df = gpd.read_file(boundary_file)
        except Exception:
            continue

        join_col = choose_join_column(geo_df, summary)
        if join_col is None:
            continue

        geo_df = geo_df.copy()
        geo_df["_join_name"] = geo_df[join_col].map(normalise_map_join_name)
        merged = geo_df.merge(summary_join, on="_join_name", how="left")
        if merged["p1_share"].notna().sum() < 10:
            continue

        map_specs = [
            ("p1_share", "P1 share of assessed BER records", OUTPUT_FIGURES["map_p1_share"]),
            ("p1_count", "P1 assessed BER record count", OUTPUT_FIGURES["map_p1_count"]),
            ("mean_priority_score", "Mean technical priority score", OUTPUT_FIGURES["map_mean_score"]),
        ]
        for column, title, path in map_specs:
            fig, ax = plt.subplots(figsize=(8, 9))
            merged.plot(column=column, legend=True, ax=ax)
            ax.set_axis_off()
            ax.set_title(title)
            plt.tight_layout()
            plt.savefig(path, dpi=200)
            plt.close(fig)
        return True, f"Created maps using boundary file: {boundary_file}"

    return False, "Boundary files were found, but no suitable county-name join column could be identified."


def format_top_list(df: pd.DataFrame, value_col: str, count_col: str | None = None, n: int = 5) -> list[str]:
    """Format a short county ranking list for notes."""
    lines: list[str] = []
    for _, row in df.head(n).iterrows():
        value = row[value_col]
        if value_col.endswith("_share"):
            value_text = f"{value:.2%}"
        elif "score" in value_col:
            value_text = f"{value:.4f}"
        else:
            value_text = f"{int(value):,}"
        extra = f", {int(row[count_col]):,} records" if count_col and count_col in row else ""
        lines.append(f"{row['county_for_national_map']}: {value_text}{extra}")
    return lines


def format_bullets(lines: list[str]) -> str:
    """Format markdown bullet lines."""
    return "\n".join(f"- {line}" for line in lines) if lines else "- Not available"


def dominant_drivers(summary: pd.DataFrame) -> str:
    """Create a cautious fuel/age interpretation for notes."""
    p1_top = summary.sort_values("p1_share", ascending=False).head(5)
    pre1978 = p1_top["share_pre_1978"].mean()
    oil = p1_top["share_p1_heating_oil"].mean()
    solid = p1_top["share_p1_solid_fuel"].mean()
    electric = p1_top["share_p1_electricity"].mean()
    gas = p1_top["share_p1_mains_gas"].mean()
    return (
        "Among the highest P1-share counties, the average share of pre-1978 assessed records is "
        f"{pre1978:.2%}. Within P1 records in those counties, average fuel shares are "
        f"heating oil {oil:.2%}, solid fuel {solid:.2%}, electricity {electric:.2%}, "
        f"and mains gas {gas:.2%}. These figures describe assessed BER record mix, not causal drivers."
    )


def write_notes(
    row_count: int,
    county_count: int,
    mapping_audit: pd.DataFrame,
    rankings: dict[str, pd.DataFrame],
    disagreement: pd.DataFrame,
    top_co2_only: pd.DataFrame,
    top_ber_only: pd.DataFrame,
    dublin_summary: pd.DataFrame,
    maps_created: bool,
    map_note: str,
) -> None:
    """Write county-priority mapping notes."""
    unusual = mapping_audit.loc[mapping_audit["county_mapping_unusual_flag"].astype(bool)]
    unusual_text = (
        "No unmapped or unusual county values were found after deterministic cleaning."
        if unusual.empty
        else "Unusual values to review: "
        + ", ".join(unusual["countyname_original"].astype(str).drop_duplicates().tolist())
    )
    dublin_text = (
        f"Dublin postal districts were present and summarised separately ({len(dublin_summary)} districts)."
        if not dublin_summary.empty
        else "No Dublin postal districts were present."
    )

    notes = f"""# County Priority Mapping Native V1 Notes

## 1. Purpose

This is a descriptive county-level extension of the final native_v1 BER/CO2 technical priority score. It summarises where high-priority assessed BER records are concentrated. It is not a new modelling branch, not a policy allocation engine, and not evidence of measured household energy use, retrofit savings, cost-effectiveness, equity targeting, or causal effects.

## 2. Dataset used

- Scored dataset: `data/processed/ber_priority_score_native_v1.parquet`
- Row count: {row_count:,}
- Priority score basis: observed cleaned `berrating` and `co2rating` percentile ranks, combined with equal baseline weight.
- P1 definition: highest-priority quintile of the final technical priority score.

## 3. County-name handling

The original SEAI `countyname` field was preserved as `countyname_original`. Dublin postal districts such as `Dublin 1`, `Dublin 7`, and `Dublin 24` were aggregated to `Dublin` for `county_for_national_map`, while the original postal detail was retained in `county_or_postal_district` and in the Dublin postal-district table. `Co.` prefixes were removed from county names. City values such as Cork City, Galway City, Limerick City, and Waterford City were aggregated to their county names for national county-level mapping.

{unusual_text}

{dublin_text}

## 4. Main county findings

Top counties by P1 assessed BER record count:

{format_bullets(format_top_list(rankings["top_p1_count"], "p1_count", "total_assessed_records"))}

Top counties by P1 share, among counties with at least {MIN_RECORDS_FOR_SHARE_RANKINGS:,} assessed records:

{format_bullets(format_top_list(rankings["top_p1_share"], "p1_share", "total_assessed_records"))}

Top counties by mean priority score:

{format_bullets(format_top_list(rankings["top_mean_score"], "mean_priority_score", "total_assessed_records"))}

These rankings need not identify the same counties. P1 count is influenced by the number of assessed records, while P1 share and mean priority score describe the composition of assessed BER records in each county.

## 5. Fuel and age decomposition

{dominant_drivers(rankings["top_p1_share"])}

The county table also reports shares for pre-1900, 1900-1944, 1945-1978, pre-1945, pre-1978, heating oil, solid fuel, electricity, and mains gas. These should be read as descriptive stock-mix indicators for assessed records.

## 6. BER-vs-CO2 spatial disagreement

The BER-vs-CO2 categories use full-dataset percentile ranks:

- `high_ber = r_ber >= 0.80`
- `high_co2 = r_co2 >= 0.80`

Top counties by high-CO2-not-high-BER share:

{format_bullets(format_top_list(top_co2_only, "high_co2_not_high_ber_share", "total_assessed_records"))}

Top counties by high-BER-not-high-CO2 share:

{format_bullets(format_top_list(top_ber_only, "high_ber_not_high_co2_share", "total_assessed_records"))}

This disagreement analysis supports using a combined BER/CO2 technical score rather than relying on BER alone.

## 7. Map-ready output

Map-ready CSV created: `outputs/tables/county_priority_map_ready_native_v1.csv`

Map status: {map_note}

If no map file was created, the map-ready CSV can be joined to an official Irish county boundary file in QGIS, Tableau, Power BI, or Python.

## 8. Interpretation caution

- These are assessed BER records, not exact homes.
- The public BER data do not include addresses or MPRNs.
- BER records are not a complete random sample of all Irish dwellings.
- County patterns are descriptive and may reflect dwelling mix, heating fuel, age, floor area, assessment timing, and sample composition.
- Results should not be interpreted as final policy allocation.

## 9. Dissertation use

Recommended main-text use: one table or figure showing top counties by P1 share, or a P1-share map if an official boundary file is joined.

Recommended appendix use: full county summary table, map-ready CSV, BER-vs-CO2 disagreement county table, and Dublin postal-district table.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")


def print_summary(
    row_count: int,
    county_count: int,
    rankings: dict[str, pd.DataFrame],
    maps_created: bool,
) -> None:
    """Print requested terminal summary."""
    print("\nCounty priority mapping native_v1 complete.")
    print(f"Row count: {row_count:,}")
    print(f"Number of county_for_national_map values: {county_count:,}")
    print("\nTop 5 counties by P1 count:")
    for line in format_top_list(rankings["top_p1_count"], "p1_count", "total_assessed_records"):
        print(f"- {line}")
    print("\nTop 5 counties by P1 share:")
    for line in format_top_list(rankings["top_p1_share"], "p1_share", "total_assessed_records"):
        print(f"- {line}")
    print(f"\nMap files created: {'yes' if maps_created else 'no'}")
    print(f"Notes path: {NOTES_FILE}")


def main() -> None:
    """Run the county-priority mapping workflow."""
    ensure_dirs()
    require_inputs()
    boundary_files = find_boundary_files()

    # Load first so we can know whether the optional Dublin figure applies.
    df = load_and_validate()
    has_dublin_postal = df["countyname_original"].map(is_dublin_postal_district).any()
    check_no_overwrite(include_dublin_figure=has_dublin_postal, include_map_figures=bool(boundary_files))

    df, mapping_audit = add_county_mapping(df)
    df = add_helper_fields(df)

    summary = county_summary(df)
    map_ready = map_ready_table(summary)
    rankings = top_rankings(summary)
    dublin_summary = dublin_postal_summary(df)
    disagreement = disagreement_summary(df)
    top_co2_only, top_ber_only = disagreement_rankings(disagreement)

    save_table(mapping_audit, OUTPUT_TABLES["mapping_audit"])
    save_table(summary, OUTPUT_TABLES["county_summary"])
    save_table(map_ready, OUTPUT_TABLES["map_ready"])
    save_table(rankings["top_p1_count"], OUTPUT_TABLES["top_p1_count"])
    save_table(rankings["top_p1_share"], OUTPUT_TABLES["top_p1_share"])
    save_table(rankings["top_mean_score"], OUTPUT_TABLES["top_mean_score"])
    save_table(rankings["top_p1_solid"], OUTPUT_TABLES["top_p1_solid"])
    save_table(rankings["top_p1_oil"], OUTPUT_TABLES["top_p1_oil"])
    save_table(dublin_summary, OUTPUT_TABLES["dublin_postal"])
    save_table(disagreement, OUTPUT_TABLES["disagreement"])
    save_table(top_co2_only, OUTPUT_TABLES["top_high_co2_only_share"])
    save_table(top_ber_only, OUTPUT_TABLES["top_high_ber_only_share"])

    create_figures(rankings, top_co2_only, dublin_summary)
    maps_created, map_note = create_optional_maps(summary)

    write_notes(
        row_count=len(df),
        county_count=summary["county_for_national_map"].nunique(dropna=False),
        mapping_audit=mapping_audit,
        rankings=rankings,
        disagreement=disagreement,
        top_co2_only=top_co2_only,
        top_ber_only=top_ber_only,
        dublin_summary=dublin_summary,
        maps_created=maps_created,
        map_note=map_note,
    )
    print_summary(
        row_count=len(df),
        county_count=summary["county_for_national_map"].nunique(dropna=False),
        rankings=rankings,
        maps_created=maps_created,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted by user.")
