"""Create cleaned BER dataset from the native canonical Parquet extract.

The previous cleaned v2 dataset was built from an Excel-limited source and is
now treated as pilot/proof-of-process. This script rebuilds the cleaned working
dataset from the full native SEAI BER text-source canonical extract.

No raw file, native canonical parquet, old cleaned dataset, or model output is
modified or overwritten.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "interim" / "ber_canonical_all_columns_native_v1.parquet"
OLD_XLSX_CLEANED = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_v2.parquet"
OLD_XLSX_SUMMARY = PROJECT_ROOT / "outputs" / "tables" / "clean_sample_summary_v2.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

CLEANED_PARQUET = PROCESSED_DIR / "ber_clean_existing_native_v1.parquet"
TEMP_CLEANED_PARQUET = PROCESSED_DIR / "ber_clean_existing_native_v1.parquet.in_progress"
CLEANED_SAMPLE_CSV = PROCESSED_DIR / "ber_clean_existing_native_v1_sample_50000.csv"

OUTPUT_PATHS = {
    "cleaning_log": TABLES_DIR / "cleaning_log_native_v1.csv",
    "cleaning_rationale": TABLES_DIR / "cleaning_rationale_native_v1.csv",
    "clean_sample_summary": TABLES_DIR / "clean_sample_summary_native_v1.csv",
    "energy_rating_counts": TABLES_DIR / "clean_energy_rating_counts_native_v1.csv",
    "dwelling_type_counts": TABLES_DIR / "clean_dwelling_type_counts_native_v1.csv",
    "heating_fuel_counts": TABLES_DIR / "clean_heating_fuel_counts_native_v1.csv",
    "feature_group_inventory": TABLES_DIR / "feature_group_inventory_native_v1.csv",
    "xlsx_comparison": TABLES_DIR / "native_clean_vs_xlsx_v2_summary_comparison_v1.csv",
    "notes": NOTES_DIR / "cleaning_native_v1_notes.md",
}

CSV_SAMPLE_ROWS = 50_000
RANDOM_STATE = 42
NATIVE_CANONICAL_ROWS = 1_411_418
BER_SCALE_CHANGE_DATE = pd.Timestamp("2026-05-24")

CORE_REQUIRED_COLUMNS = [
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
]

NUMERIC_COLUMNS_TO_COERCE = [
    "berrating",
    "co2rating",
    "groundfloorarea_sq_m",
    "year_of_construction",
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
    "uvaluedoor",
    "wallarea",
    "roofarea",
    "floorarea",
    "windowarea",
    "doorarea",
    "nostoreys",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "permeabilitytestresult",
    "thermalbridgingfactor",
    "lowenergylightingpercent",
    "totaldeliveredenergy",
    "deliverenergymainspace",
    "deliveredenergymainspace",
    "deliveredenergymainwater",
    "deliveredlightingenergy",
    "primaryenergymainspace",
    "primaryenergymainwater",
    "co2mainspace",
    "co2mainwater",
    "totalprimaryenergyfact",
    "totalco2emissions",
    "epc",
    "cpc",
    "rer",
    "renewepnren",
    "renewepren",
]

TEXT_COLUMNS_TO_STRIP = [
    "countyname",
    "dwellingtypedescr",
    "typeofrating",
    "energyrating",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "ventilationmethod",
    "purposeofrating",
]

QUALITY_ISSUE_FLAGS = [
    "flag_ber_missing",
    "flag_co2_missing",
    "flag_ber_nonpositive",
    "flag_co2_negative",
    "flag_ber_extreme_high",
    "flag_co2_extreme_high",
    "flag_floor_area_missing",
    "flag_floor_area_nonpositive",
    "flag_floor_area_extreme_high",
    "flag_future_construction_year",
    "flag_assessment_year_invalid",
    "flag_wall_uvalue_implausible",
    "flag_roof_uvalue_implausible",
    "flag_floor_uvalue_implausible",
    "flag_window_uvalue_implausible",
    "flag_hs_eff_extreme",
    "flag_wh_eff_extreme",
]

UNCERTAINTY_VALUE_COLUMNS = [
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "ventilationmethod",
]

CLEANING_RATIONALE_ROWS = [
    {
        "cleaning_rule": "Keep Existing ratings only",
        "rationale": "Retrofit prioritisation focuses on the existing BER-rated housing stock.",
        "risk_or_limitation": "Results do not describe Final or Provisional ratings.",
        "dissertation_wording_note": "State that the cleaned dataset is restricted to existing-dwelling BER records.",
    },
    {
        "cleaning_rule": "Remove missing BerRating or CO2Rating",
        "rationale": "Valid target outcomes are required for target-led EDA and modelling.",
        "risk_or_limitation": "If missing targets are non-random, they are outside the supervised target frame.",
        "dissertation_wording_note": "Targets are modelled BER/DEAP asset-performance outputs.",
    },
    {
        "cleaning_rule": "Remove BerRating <= 0",
        "rationale": "Non-positive BER values are rare edge cases and are not central to high-energy prioritisation.",
        "risk_or_limitation": "These may include high-renewable/export artefacts; avoid claiming they are impossible.",
        "dissertation_wording_note": "Treat as a documented main-sample decision and sensitivity-test later.",
    },
    {
        "cleaning_rule": "Remove CO2Rating < 0",
        "rationale": "Negative CO2 values are rare edge cases and are not central to high-emissions prioritisation.",
        "risk_or_limitation": "These may include high-renewable/export artefacts; avoid overstatement.",
        "dissertation_wording_note": "Treat as a scope decision, not a physical impossibility claim.",
    },
    {
        "cleaning_rule": "Remove BerRating > 1500",
        "rationale": "Extreme target values can distort EDA and model training.",
        "risk_or_limitation": "Outlier thresholds should be sensitivity-tested because the project concerns high-priority dwellings.",
        "dissertation_wording_note": "Do not imply genuine poor-performing dwellings are intentionally removed.",
    },
    {
        "cleaning_rule": "Remove CO2Rating > 500",
        "rationale": "Extreme emissions target values can distort EDA and model training.",
        "risk_or_limitation": "Threshold choice should be sensitivity-tested.",
        "dissertation_wording_note": "Report this as distributional cleaning.",
    },
    {
        "cleaning_rule": "Remove missing/non-positive floor area and floor area > 1000",
        "rationale": "The main sample should represent plausible domestic dwellings.",
        "risk_or_limitation": "Very large or invalid floor areas may be unusual legitimate cases or data errors.",
        "dissertation_wording_note": "State that floor-area thresholds define the main residential analysis sample.",
    },
    {
        "cleaning_rule": "Remove Year_of_Construction > 2026",
        "rationale": "Future construction years are invalid for this project timeline.",
        "risk_or_limitation": "Small number of records removed for temporal validity.",
        "dissertation_wording_note": "Required before construction-age feature engineering.",
    },
    {
        "cleaning_rule": "Remove invalid assessment years",
        "rationale": "Assessment years must be valid for temporal EDA and temporal model splits.",
        "risk_or_limitation": "Rows with invalid/unparseable assessment dates are excluded from the main cleaned sample.",
        "dissertation_wording_note": "Cleaned native_v1 keeps valid years 2009-2026.",
    },
    {
        "cleaning_rule": "Set implausible U-values to missing",
        "rationale": "Suspect technical predictor cells should not remove otherwise usable target records.",
        "risk_or_limitation": "Full technical models must handle these missing values explicitly.",
        "dissertation_wording_note": "Rows are retained; only implausible predictor cells are sanitised.",
    },
    {
        "cleaning_rule": "Set heating/water efficiency > 1000 to missing",
        "rationale": "Extreme predictor values are sanitised without deleting valid target records.",
        "risk_or_limitation": "Values above 100 but below 1000 are retained, matching v2 logic.",
        "dissertation_wording_note": "Heating efficiency >100 is not automatically removed.",
    },
]


def ensure_dirs() -> None:
    """Create required output directories."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def require_absent(path: Path) -> None:
    """Prevent accidental overwrites."""
    if path.exists():
        raise FileExistsError(f"Output already exists and will not be overwritten: {path}")


def check_outputs_absent() -> None:
    """Fail early if exact native v1 outputs already exist."""
    for path in [
        CLEANED_PARQUET,
        CLEANED_SAMPLE_CSV,
        *OUTPUT_PATHS.values(),
    ]:
        require_absent(path)


def display_path(path: Path) -> str:
    """Return a compact project-relative path when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def snake_case(column_name: str) -> str:
    """Create a conservative snake_case version of a column name."""
    name = str(column_name).strip()
    special_names = {
        "DateOfAssessment_raw": "date_of_assessment_raw",
        "DateOfAssessment_parsed": "date_of_assessment_parsed",
    }
    if name in special_names:
        return special_names[name]
    name = re.sub(r"[^0-9A-Za-z]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_").lower()


def standardise_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename every column to snake_case-style cleaned names."""
    rename_map: dict[str, str] = {}
    seen: dict[str, int] = {}
    for original_column in frame.columns:
        clean_name = snake_case(str(original_column))
        seen[clean_name] = seen.get(clean_name, 0) + 1
        if seen[clean_name] > 1:
            clean_name = f"{clean_name}_{seen[clean_name]}"
        rename_map[original_column] = clean_name
    return frame.rename(columns=rename_map)


def ensure_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Ensure required working columns exist."""
    for column in columns:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame


def clean_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Trim key text columns and convert empty strings to missing values."""
    for column in TEXT_COLUMNS_TO_STRIP:
        if column in frame.columns:
            frame[column] = frame[column].astype("string").str.strip()
            frame[column] = frame[column].mask(frame[column].eq(""), pd.NA)
    return frame


def coerce_numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce expected numeric columns."""
    for column in NUMERIC_COLUMNS_TO_COERCE:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def normalise_date_string(source: pd.Series) -> pd.Series:
    """Normalise date strings and mark placeholders missing."""
    if pd.api.types.is_datetime64_any_dtype(source):
        date_string = source.dt.strftime("%b %d %Y %I:%M%p").astype("string")
    else:
        date_string = source.astype("string")
    cleaned = date_string.str.replace(r"\s+", " ", regex=True).str.strip()
    return cleaned.mask(
        cleaned.isna()
        | cleaned.eq("")
        | cleaned.str.lower().isin({"nat", "nan", "none", "<na>"})
    )


def valid_assessment_datetime(source: pd.Series) -> pd.Series:
    """Parse dates and set values outside 2009-2026 to missing."""
    parsed = pd.to_datetime(source, errors="coerce")
    years = parsed.dt.year
    invalid = (
        parsed.isna()
        | years.lt(2009).fillna(True)
        | years.gt(2026).fillna(True)
    )
    parsed = parsed.mask(invalid)
    # Convert back through strings after masking so out-of-range datetimes do
    # not force a wider timestamp unit that later breaks Parquet writing.
    return pd.to_datetime(parsed.astype("string"), errors="coerce")


def parse_or_verify_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Create consistent assessment date fields and flags."""
    parsed_source = None
    for candidate in ["date_of_assessment_parsed", "dateofassessment_parsed"]:
        if candidate in frame.columns:
            parsed_source = frame[candidate]
            break

    raw_source = None
    for candidate in ["date_of_assessment_raw", "dateofassessment_raw", "dateofassessment"]:
        if candidate in frame.columns:
            raw_source = frame[candidate]
            break

    if raw_source is not None:
        frame["date_of_assessment_raw"] = normalise_date_string(raw_source)
    elif parsed_source is not None:
        frame["date_of_assessment_raw"] = normalise_date_string(parsed_source)
    else:
        frame["date_of_assessment_raw"] = pd.NA

    parsed = (
        valid_assessment_datetime(parsed_source)
        if parsed_source is not None
        else pd.Series(pd.NaT, index=frame.index)
    )
    reparsed_from_raw = valid_assessment_datetime(
        pd.to_datetime(
            frame["date_of_assessment_raw"],
            format="%b %d %Y %I:%M%p",
            errors="coerce",
        )
    )
    frame["date_of_assessment_parsed"] = parsed.fillna(reparsed_from_raw)
    frame["date_of_assessment"] = frame["date_of_assessment_parsed"]
    frame["assessment_year"] = frame["date_of_assessment"].dt.year.astype("Int64")
    frame["flag_assessment_year_invalid"] = (
        frame["date_of_assessment"].isna()
        | frame["assessment_year"].lt(2009).fillna(False)
        | frame["assessment_year"].gt(2026).fillna(False)
    )
    frame["flag_after_ber_scale_change"] = (
        frame["date_of_assessment"].gt(BER_SCALE_CHANGE_DATE).fillna(False)
    )

    # Compact aliases requested for the native-v1 cleaned output.
    frame["dateofassessment_raw"] = frame["date_of_assessment_raw"]
    frame["dateofassessment_parsed"] = frame["date_of_assessment_parsed"]
    return frame


def add_cleaning_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Create cleaning flags before exclusions."""
    frame["flag_existing_rating"] = frame["typeofrating"].eq("Existing").fillna(False)
    frame["flag_ber_missing"] = frame["berrating"].isna()
    frame["flag_co2_missing"] = frame["co2rating"].isna()
    frame["flag_ber_nonpositive"] = frame["berrating"].le(0).fillna(False)
    frame["flag_co2_negative"] = frame["co2rating"].lt(0).fillna(False)
    frame["flag_ber_extreme_high"] = frame["berrating"].gt(1500).fillna(False)
    frame["flag_co2_extreme_high"] = frame["co2rating"].gt(500).fillna(False)
    frame["flag_floor_area_missing"] = frame["groundfloorarea_sq_m"].isna()
    frame["flag_floor_area_nonpositive"] = frame["groundfloorarea_sq_m"].le(0).fillna(False)
    frame["flag_floor_area_extreme_high"] = frame["groundfloorarea_sq_m"].gt(1000).fillna(False)
    frame["flag_future_construction_year"] = frame["year_of_construction"].gt(2026).fillna(False)
    frame["flag_wall_uvalue_implausible"] = (
        frame["uvaluewall"].lt(0) | frame["uvaluewall"].gt(3)
    ).fillna(False)
    frame["flag_roof_uvalue_implausible"] = (
        frame["uvalueroof"].lt(0) | frame["uvalueroof"].gt(3)
    ).fillna(False)
    frame["flag_floor_uvalue_implausible"] = (
        frame["uvaluefloor"].lt(0) | frame["uvaluefloor"].gt(3)
    ).fillna(False)
    frame["flag_window_uvalue_implausible"] = (
        frame["uvaluewindow"].lt(0) | frame["uvaluewindow"].gt(6)
    ).fillna(False)
    frame["flag_hs_eff_extreme"] = frame["hsmainsystemefficiency"].gt(1000).fillna(False)
    frame["flag_wh_eff_extreme"] = frame["whmainsystemeff"].gt(1000).fillna(False)
    frame["data_quality_issue_count"] = frame[QUALITY_ISSUE_FLAGS].sum(axis=1)
    return frame


def add_log_row(
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    rule: str,
    rows_before: int,
    rows_after: int,
    starting_rows: int,
    rationale: str,
) -> None:
    """Append one cleaning-log row."""
    rows_removed = rows_before - rows_after
    cleaning_log.append(
        {
            "step_number": step_number,
            "rule": rule,
            "rows_before": rows_before,
            "rows_removed": rows_removed,
            "rows_after": rows_after,
            "percent_removed_from_previous": round((rows_removed / rows_before * 100) if rows_before else 0.0, 6),
            "percent_removed_from_start": round((rows_removed / starting_rows * 100) if starting_rows else 0.0, 6),
            "rationale": rationale,
        }
    )


def apply_filter_step(
    frame: pd.DataFrame,
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    rule: str,
    keep_mask: pd.Series,
    starting_rows: int,
    rationale: str,
) -> pd.DataFrame:
    """Apply a row-exclusion rule and log it."""
    rows_before = len(frame)
    out = frame.loc[keep_mask.fillna(False)].copy()
    add_log_row(cleaning_log, step_number, rule, rows_before, len(out), starting_rows, rationale)
    return out


def apply_set_missing_step(
    frame: pd.DataFrame,
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    rule: str,
    masks_by_column: dict[str, pd.Series],
    starting_rows: int,
    rationale: str,
) -> pd.DataFrame:
    """Set suspect predictor values to missing without removing rows."""
    rows_before = len(frame)
    cells_set_missing = 0
    for column, mask in masks_by_column.items():
        clean_mask = mask.fillna(False)
        cells_set_missing += int(clean_mask.sum())
        frame.loc[clean_mask, column] = pd.NA
    add_log_row(
        cleaning_log,
        step_number,
        rule,
        rows_before,
        len(frame),
        starting_rows,
        f"{rationale} Cells set to missing: {cells_set_missing:,}.",
    )
    return frame


def apply_cleaning_rules(frame: pd.DataFrame, starting_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply native-v1 cleaning rules using v2 thresholds."""
    cleaning_log: list[dict[str, Any]] = []
    frame = apply_filter_step(frame, cleaning_log, 1, "Keep existing ratings", frame["flag_existing_rating"], starting_rows, "Keep TypeofRating == Existing.")
    frame = apply_filter_step(frame, cleaning_log, 2, "Remove missing target values", ~(frame["flag_ber_missing"] | frame["flag_co2_missing"]), starting_rows, "Remove rows with missing BerRating or CO2Rating.")
    frame = apply_filter_step(frame, cleaning_log, 3, "Remove non-positive BER ratings", ~frame["flag_ber_nonpositive"], starting_rows, "Remove rows with BerRating <= 0.")
    frame = apply_filter_step(frame, cleaning_log, 4, "Remove negative CO2 ratings", ~frame["flag_co2_negative"], starting_rows, "Remove rows with CO2Rating < 0.")
    frame = apply_filter_step(frame, cleaning_log, 5, "Remove extreme high BER ratings", ~frame["flag_ber_extreme_high"], starting_rows, "Remove rows with BerRating > 1500.")
    frame = apply_filter_step(frame, cleaning_log, 6, "Remove extreme high CO2 ratings", ~frame["flag_co2_extreme_high"], starting_rows, "Remove rows with CO2Rating > 500.")
    frame = apply_filter_step(
        frame,
        cleaning_log,
        7,
        "Remove missing or non-positive floor area",
        ~(frame["flag_floor_area_missing"] | frame["flag_floor_area_nonpositive"]),
        starting_rows,
        "Remove rows with missing or non-positive GroundFloorArea(sq m).",
    )
    frame = apply_filter_step(frame, cleaning_log, 8, "Remove extreme high floor area", ~frame["flag_floor_area_extreme_high"], starting_rows, "Remove rows with GroundFloorArea(sq m) > 1000.")
    frame = apply_filter_step(frame, cleaning_log, 9, "Remove future construction years", ~frame["flag_future_construction_year"], starting_rows, "Remove rows with Year_of_Construction > 2026.")
    frame = apply_filter_step(frame, cleaning_log, 10, "Remove invalid assessment years", ~frame["flag_assessment_year_invalid"], starting_rows, "Remove rows with missing/unparseable assessment date, assessment_year < 2009, or assessment_year > 2026.")
    frame = apply_set_missing_step(
        frame,
        cleaning_log,
        11,
        "Set implausible U-values to missing",
        {
            "uvaluewall": frame["flag_wall_uvalue_implausible"],
            "uvalueroof": frame["flag_roof_uvalue_implausible"],
            "uvaluefloor": frame["flag_floor_uvalue_implausible"],
            "uvaluewindow": frame["flag_window_uvalue_implausible"],
        },
        starting_rows,
        "Set U-values outside v2 plausibility thresholds to missing rather than removing rows.",
    )
    frame = apply_set_missing_step(
        frame,
        cleaning_log,
        12,
        "Set extreme heating efficiency to missing",
        {"hsmainsystemefficiency": frame["flag_hs_eff_extreme"]},
        starting_rows,
        "Set HSMainSystemEfficiency > 1000 to missing rather than removing rows.",
    )
    frame = apply_set_missing_step(
        frame,
        cleaning_log,
        13,
        "Set extreme water heating efficiency to missing",
        {"whmainsystemeff": frame["flag_wh_eff_extreme"]},
        starting_rows,
        "Set WHMainSystemEff > 1000 to missing rather than removing rows.",
    )
    return frame, pd.DataFrame(cleaning_log)


def add_engineered_variables(frame: pd.DataFrame) -> pd.DataFrame:
    """Create native-v1 engineered variables matching v2."""
    frame["construction_age"] = frame["assessment_year"] - frame["year_of_construction"]
    frame["construction_period"] = pd.cut(
        frame["year_of_construction"],
        bins=[float("-inf"), 1900, 1945, 1979, 1994, 2006, 2012, 2021, float("inf")],
        labels=["pre_1900", "1900_1944", "1945_1978", "1979_1993", "1994_2005", "2006_2011", "2012_2020", "2021_plus"],
        right=False,
    )
    frame["floor_area_band"] = pd.cut(
        frame["groundfloorarea_sq_m"],
        bins=[float("-inf"), 50, 80, 120, 180, 300, float("inf")],
        labels=["under_50", "50_80", "80_120", "120_180", "180_300", "300_plus"],
        right=False,
    )

    fuel = frame["mainspaceheatingfuel"].astype("string")
    frame["is_electric_heating"] = fuel.str.contains("electric", case=False, na=False)
    frame["is_oil_heating"] = fuel.str.contains("oil", case=False, na=False)
    frame["is_lpg_heating"] = fuel.str.contains("lpg|propane|butane", case=False, na=False, regex=True)
    frame["is_gas_heating"] = fuel.str.contains("gas|lpg|propane|butane", case=False, na=False, regex=True)
    frame["is_solid_fuel_heating"] = fuel.str.contains("solid|coal|peat|wood|biomass|smokeless|anthracite", case=False, na=False, regex=True)
    frame["is_biomass_heating"] = fuel.str.contains("wood|biomass|pellet|chips", case=False, na=False, regex=True)
    frame["uncertainty_penalty"] = frame[UNCERTAINTY_VALUE_COLUMNS].isna().sum(axis=1)
    frame["uncertainty_penalty"] += frame["flag_assessment_year_invalid"].astype(int)
    frame["temporal_sensitivity_flag_count"] = frame["flag_after_ber_scale_change"].astype(int)
    return frame


def value_counts_table(frame: pd.DataFrame, column: str, category_name: str = "category") -> pd.DataFrame:
    """Create category counts with percentages."""
    table = (
        frame[column]
        .fillna("<MISSING>")
        .value_counts(dropna=False)
        .rename_axis(category_name)
        .reset_index(name="count")
    )
    table["percent"] = table["count"].div(len(frame)).mul(100).round(6) if len(frame) else 0.0
    return table


def heating_fuel_counts_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Create counts for main space and water heating fuels."""
    tables = []
    for column in ["mainspaceheatingfuel", "mainwaterheatingfuel"]:
        table = value_counts_table(frame, column, "category")
        table.insert(0, "fuel_column", column)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def clean_sample_summary_table(frame: pd.DataFrame, starting_rows: int) -> pd.DataFrame:
    """Create the native-v1 cleaned sample summary."""
    final_rows = len(frame)
    post_scale_count = int(frame["flag_after_ber_scale_change"].sum())
    negative_age_count = int(frame["construction_age"].lt(0).fillna(False).sum())
    missing_space = int(frame["mainspaceheatingfuel"].isna().sum())
    missing_water = int(frame["mainwaterheatingfuel"].isna().sum())
    rows = [
        ("starting_rows", starting_rows),
        ("final_cleaned_rows", final_rows),
        ("percent_retained", round((final_rows / starting_rows * 100) if starting_rows else 0.0, 6)),
        ("column_count", len(frame.columns)),
        ("min_assessment_year", frame["assessment_year"].min()),
        ("max_assessment_year", frame["assessment_year"].max()),
        ("flag_after_ber_scale_change_count", post_scale_count),
        ("flag_after_ber_scale_change_percent", round((post_scale_count / final_rows * 100) if final_rows else 0.0, 6)),
        ("mean_berrating", frame["berrating"].mean()),
        ("median_berrating", frame["berrating"].median()),
        ("mean_co2rating", frame["co2rating"].mean()),
        ("median_co2rating", frame["co2rating"].median()),
        ("mean_groundfloorarea_sq_m", frame["groundfloorarea_sq_m"].mean()),
        ("median_groundfloorarea_sq_m", frame["groundfloorarea_sq_m"].median()),
        ("mean_uncertainty_penalty", frame["uncertainty_penalty"].mean()),
        ("max_uncertainty_penalty", frame["uncertainty_penalty"].max()),
        ("construction_age_lt_0_count", negative_age_count),
        ("construction_age_lt_0_percent", round((negative_age_count / final_rows * 100) if final_rows else 0.0, 6)),
        ("missing_mainspaceheatingfuel_count", missing_space),
        ("missing_mainspaceheatingfuel_percent", round((missing_space / final_rows * 100) if final_rows else 0.0, 6)),
        ("missing_mainwaterheatingfuel_count", missing_water),
        ("missing_mainwaterheatingfuel_percent", round((missing_water / final_rows * 100) if final_rows else 0.0, 6)),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def classify_feature(column_name: str) -> dict[str, str]:
    """Classify one cleaned native column for feature inventory."""
    model_a_main = {
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "groundfloorarea_sq_m",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
    }
    model_a_sensitivity = {
        "ventilationmethod",
        "year_of_construction",
        "construction_age",
        "floor_area_band",
        "assessment_year",
        "purposeofrating",
    }
    targets = {"berrating", "co2rating", "energyrating"}
    priority = {
        "berrating",
        "co2rating",
        "construction_period",
        "mainspaceheatingfuel",
        "dwellingtypedescr",
        "groundfloorarea_sq_m",
        "uncertainty_penalty",
        "flag_after_ber_scale_change",
    }
    high_leakage_exact = {
        "energyrating",
        "epc",
        "cpc",
        "totalprimaryenergyfact",
        "totalco2emissions",
        "totaldeliveredenergy",
        "rer",
        "renewepnren",
        "renewepren",
    }
    high_leakage_prefixes = (
        "deliveredenergy",
        "primaryenergy",
        "co2lighting",
        "co2pumpsfans",
        "co2main",
        "co2secondary",
        "co2supplementary",
    )
    technical_terms = (
        "uvalue",
        "area",
        "height",
        "eff",
        "efficiency",
        "vent",
        "permeability",
        "thermal",
        "lighting",
        "renew",
        "solar",
        "boiler",
        "heat",
        "water",
        "loss",
        "cylinder",
        "chimney",
        "flue",
        "fan",
    )

    if column_name in targets:
        feature_group = "targets"
        leakage_risk = "high"
        model_a_allowed = "no"
        model_b_candidate = "no"
        notes = "Target or rating outcome; do not use as predictor."
    elif column_name in model_a_main:
        feature_group = "restricted_screening_features"
        leakage_risk = "low"
        model_a_allowed = "yes"
        model_b_candidate = "yes"
        notes = "Main low-information Model A feature."
    elif column_name in model_a_sensitivity:
        feature_group = "restricted_screening_sensitivity_features"
        leakage_risk = "medium" if column_name in {"ventilationmethod", "construction_age", "purposeofrating"} else "low"
        model_a_allowed = "sensitivity"
        model_b_candidate = "yes"
        notes = "Sensitivity-only for Model A."
    elif column_name in high_leakage_exact or column_name.startswith(high_leakage_prefixes):
        feature_group = "high_leakage_exclude_from_predictive_models"
        leakage_risk = "high"
        model_a_allowed = "no"
        model_b_candidate = "no"
        notes = "Direct or near-direct BER calculation output; exclude from predictive feature sets."
    elif any(term in column_name for term in technical_terms):
        feature_group = "full_technical_explanatory_features"
        leakage_risk = "medium"
        model_a_allowed = "no"
        model_b_candidate = "yes"
        notes = "Detailed BER technical input; interpret cautiously in full technical model."
    elif column_name in priority or column_name.startswith("flag_") or column_name == "uncertainty_penalty":
        feature_group = "priority_score_or_quality_features"
        leakage_risk = "low"
        model_a_allowed = "no"
        model_b_candidate = "sensitivity"
        notes = "Derived quality, transparency, or priority-score support feature."
    else:
        feature_group = "other_canonical_fields"
        leakage_risk = "medium"
        model_a_allowed = "no"
        model_b_candidate = "sensitivity"
        notes = "Review before modelling."

    return {
        "column_name": column_name,
        "feature_group": feature_group,
        "leakage_risk": leakage_risk,
        "model_a_allowed": model_a_allowed,
        "model_b_candidate": model_b_candidate,
        "notes": notes,
    }


def feature_group_inventory_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Create native feature inventory."""
    return pd.DataFrame([classify_feature(column) for column in frame.columns])


def cleaning_rationale_table() -> pd.DataFrame:
    """Create native cleaning rationale table."""
    return pd.DataFrame(
        CLEANING_RATIONALE_ROWS,
        columns=["cleaning_rule", "rationale", "risk_or_limitation", "dissertation_wording_note"],
    )


def summary_metric(summary: pd.DataFrame, metric: str) -> Any:
    """Return a value from a metric/value summary table."""
    match = summary.loc[summary["metric"].eq(metric), "value"]
    return match.iloc[0] if not match.empty else pd.NA


def create_xlsx_comparison(native_summary: pd.DataFrame, native_frame: pd.DataFrame) -> pd.DataFrame:
    """Compare native-v1 summary with old xlsx-based v2 where available."""
    rows = []
    if OLD_XLSX_SUMMARY.exists():
        old_summary = pd.read_csv(OLD_XLSX_SUMMARY)
    else:
        old_summary = pd.DataFrame(columns=["metric", "value"])

    metric_pairs = [
        ("starting_rows", "starting_rows", "starting_raw_rows"),
        ("final_cleaned_rows", "final_cleaned_rows", "final_cleaned_rows"),
        ("percent_retained", "percent_retained", "percent_retained"),
        ("column_count", "column_count", "final_columns"),
        ("min_assessment_year", "min_assessment_year", "assessment_year_min"),
        ("max_assessment_year", "max_assessment_year", "assessment_year_max"),
        ("flag_after_ber_scale_change_count", "flag_after_ber_scale_change_count", "post_scale_change_count"),
        ("flag_after_ber_scale_change_percent", "flag_after_ber_scale_change_percent", "post_scale_change_percent"),
        ("mean_berrating", "mean_berrating", "mean_berrating"),
        ("median_berrating", "median_berrating", "median_berrating"),
        ("mean_co2rating", "mean_co2rating", "mean_co2rating"),
        ("median_co2rating", "median_co2rating", "median_co2rating"),
    ]
    for old_metric, native_metric, label in metric_pairs:
        old_value = summary_metric(old_summary, old_metric)
        native_value = summary_metric(native_summary, native_metric)
        try:
            difference = float(native_value) - float(old_value)
        except Exception:
            difference = pd.NA
        rows.append(
            {
                "comparison_metric": label,
                "xlsx_v2_value": old_value,
                "native_v1_value": native_value,
                "native_minus_xlsx_v2": difference,
                "note": "Old xlsx-based v2 is pilot/proof-of-process only.",
            }
        )

    old_final = summary_metric(old_summary, "final_cleaned_rows")
    rows.append(
        {
            "comparison_metric": "additional_cleaned_rows_in_native",
            "xlsx_v2_value": old_final,
            "native_v1_value": len(native_frame),
            "native_minus_xlsx_v2": (len(native_frame) - float(old_final)) if pd.notna(old_final) else pd.NA,
            "note": "Native v1 should replace xlsx v2 for final EDA/modelling if validated.",
        }
    )
    return pd.DataFrame(rows)


def write_notes(
    cleaning_log: pd.DataFrame,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    """Write native cleaning notes."""
    metric = lambda name: summary_metric(summary, name)
    removed_lines = "\n".join(
        f"- Step {int(row['step_number'])}: {row['rule']} removed {int(row['rows_removed']):,} rows; rows after: {int(row['rows_after']):,}."
        for _, row in cleaning_log.iterrows()
    )
    additional_rows = comparison.loc[
        comparison["comparison_metric"].eq("additional_cleaned_rows_in_native"),
        "native_minus_xlsx_v2",
    ]
    additional_text = "not available" if additional_rows.empty or pd.isna(additional_rows.iloc[0]) else f"{int(float(additional_rows.iloc[0])):,}"

    notes = f"""# Cleaning Native V1 Notes

## Purpose

This cleaned dataset rebuilds the working BER dataset from the full native SEAI text source after the Excel truncation issue was identified.

## Source

- Native canonical input path: `data/interim/ber_canonical_all_columns_native_v1.parquet`
- Native canonical row count: {NATIVE_CANONICAL_ROWS:,}
- Old Excel source: `data/raw/BERPublicsearch (DATASET).xlsx`
- The old Excel source was truncated at 1,048,575 data rows.
- Previous xlsx-based cleaned v2 is pilot/proof-of-process only.

## Cleaning rules

{removed_lines}

## Final cleaned dataset

- Final rows: {int(metric('final_cleaned_rows')):,}
- Final columns: {int(metric('column_count')):,}
- Percent retained: {float(metric('percent_retained')):.6f}%
- Assessment-year range: {int(metric('min_assessment_year'))} to {int(metric('max_assessment_year'))}
- Post-scale-change records: {int(metric('flag_after_ber_scale_change_count')):,} ({float(metric('flag_after_ber_scale_change_percent')):.6f}%)
- Mean `berrating`: {float(metric('mean_berrating')):.4f}
- Median `berrating`: {float(metric('median_berrating')):.4f}
- Mean `co2rating`: {float(metric('mean_co2rating')):.4f}
- Median `co2rating`: {float(metric('median_co2rating')):.4f}
- `construction_age < 0` count: {int(metric('construction_age_lt_0_count')):,}

## Comparison with old xlsx-based v2

Native v1 has {additional_text} more cleaned rows than old xlsx-based v2. Key target summaries should now be reviewed in `outputs/tables/native_clean_vs_xlsx_v2_summary_comparison_v1.csv` before final EDA and modelling are rerun.

## Important caution

The native_v1 cleaned dataset should now replace xlsx-based v2 as the main working dataset for final EDA, Model A, SHAP and technical priority score.

## Next step

Run a comparison review between xlsx v2 and native_v1, then rerun EDA on native_v1.
"""
    OUTPUT_PATHS["notes"].write_text(notes, encoding="utf-8")


def print_summary(summary: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Print terminal summary."""
    metric = lambda name: summary_metric(summary, name)
    additional_rows = comparison.loc[
        comparison["comparison_metric"].eq("additional_cleaned_rows_in_native"),
        "native_minus_xlsx_v2",
    ]
    additional = "not available" if additional_rows.empty or pd.isna(additional_rows.iloc[0]) else f"{int(float(additional_rows.iloc[0])):,}"

    print("\nNative cleaning v1 summary")
    print(f"Native canonical starting rows: {NATIVE_CANONICAL_ROWS:,}")
    print(f"Final cleaned rows: {int(metric('final_cleaned_rows')):,}")
    print(f"Percent retained: {float(metric('percent_retained')):.6f}%")
    print(f"Additional rows vs xlsx cleaned v2: {additional}")
    print(f"Assessment-year range: {int(metric('min_assessment_year'))} to {int(metric('max_assessment_year'))}")
    print(f"Post-scale-change count: {int(metric('flag_after_ber_scale_change_count')):,}")
    print(f"Mean/median berrating: {float(metric('mean_berrating')):.4f} / {float(metric('median_berrating')):.4f}")
    print(f"Mean/median co2rating: {float(metric('mean_co2rating')):.4f} / {float(metric('median_co2rating')):.4f}")
    print(f"construction_age < 0 count: {int(metric('construction_age_lt_0_count')):,}")
    print(f"Output parquet path: {CLEANED_PARQUET}")
    print(f"Notes path: {OUTPUT_PATHS['notes']}")


def main() -> None:
    """Run native-v1 cleaning."""
    ensure_dirs()
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Native canonical parquet not found: {INPUT_FILE}")
    check_outputs_absent()

    print(f"Loading native canonical parquet: {INPUT_FILE}")
    frame = pd.read_parquet(INPUT_FILE)
    starting_rows = len(frame)
    print(f"Native canonical starting rows: {starting_rows:,}")

    frame = standardise_column_names(frame)
    frame = ensure_columns(frame, CORE_REQUIRED_COLUMNS)
    frame = clean_text_columns(frame)
    frame = coerce_numeric_columns(frame)
    frame = parse_or_verify_dates(frame)
    frame = add_cleaning_flags(frame)
    frame, cleaning_log = apply_cleaning_rules(frame, starting_rows)
    frame = add_engineered_variables(frame)

    summary = clean_sample_summary_table(frame, starting_rows)
    comparison = create_xlsx_comparison(summary, frame)

    print("Saving cleaned native dataset and audit outputs...")
    frame.to_parquet(TEMP_CLEANED_PARQUET, index=False)
    TEMP_CLEANED_PARQUET.rename(CLEANED_PARQUET)
    sample = frame.sample(n=min(CSV_SAMPLE_ROWS, len(frame)), random_state=RANDOM_STATE)
    sample.to_csv(CLEANED_SAMPLE_CSV, index=False)
    cleaning_log.to_csv(OUTPUT_PATHS["cleaning_log"], index=False)
    cleaning_rationale_table().to_csv(OUTPUT_PATHS["cleaning_rationale"], index=False)
    summary.to_csv(OUTPUT_PATHS["clean_sample_summary"], index=False)
    value_counts_table(frame, "energyrating", "category").to_csv(OUTPUT_PATHS["energy_rating_counts"], index=False)
    value_counts_table(frame, "dwellingtypedescr", "category").to_csv(OUTPUT_PATHS["dwelling_type_counts"], index=False)
    heating_fuel_counts_table(frame).to_csv(OUTPUT_PATHS["heating_fuel_counts"], index=False)
    feature_group_inventory_table(frame).to_csv(OUTPUT_PATHS["feature_group_inventory"], index=False)
    comparison.to_csv(OUTPUT_PATHS["xlsx_comparison"], index=False)
    write_notes(cleaning_log, summary, comparison)
    print_summary(summary, comparison)


if __name__ == "__main__":
    main()
