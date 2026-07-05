"""Create cleaned BER dataset v2 from the canonical all-column Parquet extract.

This script replaces the earlier narrow v1 extract as the main cleaned analysis
dataset. It keeps all canonical columns, applies transparent v2 cleaning rules,
adds engineered variables, and records feature-use groups for restricted
screening, full technical explanation, clustering, and priority scoring.

No modelling or charting is performed here.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "interim" / "ber_canonical_all_columns.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

CLEANED_PARQUET = PROCESSED_DIR / "ber_clean_existing_v2.parquet"
CLEANED_SAMPLE_CSV = PROCESSED_DIR / "ber_clean_existing_v2_sample_50000.csv"
CSV_SAMPLE_ROWS = 50_000
BER_SCALE_CHANGE_DATE = pd.Timestamp("2026-05-24")

OUTPUT_PATHS = {
    "cleaned_parquet": CLEANED_PARQUET,
    "cleaned_csv_sample": CLEANED_SAMPLE_CSV,
    "column_mapping": TABLES_DIR / "column_name_mapping_v2.csv",
    "cleaning_log": TABLES_DIR / "cleaning_log_v2.csv",
    "cleaning_rationale": TABLES_DIR / "cleaning_rationale_v2.csv",
    "clean_sample_summary": TABLES_DIR / "clean_sample_summary_v2.csv",
    "energy_rating_counts": TABLES_DIR / "clean_energy_rating_counts_v2.csv",
    "dwelling_type_counts": TABLES_DIR / "clean_dwelling_type_counts_v2.csv",
    "heating_fuel_counts": TABLES_DIR / "clean_heating_fuel_counts_v2.csv",
    "feature_group_inventory": TABLES_DIR / "feature_group_inventory_v2.csv",
    "notes": NOTES_DIR / "cleaning_v2_notes.md",
}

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

CLEANING_RATIONALE_COLUMNS = [
    "rule_id",
    "variable",
    "threshold_or_condition",
    "action_taken",
    "reason_for_rule",
    "audit_evidence",
    "key_paper_or_method_support",
    "dissertation_note",
    "sensitivity_check_needed",
]

CLEANING_RATIONALE_ROWS = [
    {
        "rule_id": "step_01_keep_existing",
        "variable": "typeofrating",
        "threshold_or_condition": "TypeofRating == Existing",
        "action_taken": "Keep matching rows; exclude non-existing ratings.",
        "reason_for_rule": "Retrofit prioritisation is focused on the existing housing stock.",
        "audit_evidence": "Full profile showed Existing, Final, and Provisional rating types.",
        "key_paper_or_method_support": "Cohort definition before modelling; BER validation logic.",
        "dissertation_note": "Results apply to existing BER records.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_02_remove_missing_targets",
        "variable": "berrating; co2rating",
        "threshold_or_condition": "BerRating missing OR CO2Rating missing",
        "action_taken": "Remove row.",
        "reason_for_rule": "Valid target outcomes are required for target-led EDA and modelling.",
        "audit_evidence": "Full profile showed BerRating and CO2Rating have full coverage.",
        "key_paper_or_method_support": "Complete target requirement for supervised modelling.",
        "dissertation_note": "Targets are BER/DEAP modelled asset-performance outputs.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_03_remove_ber_nonpositive",
        "variable": "berrating",
        "threshold_or_condition": "BerRating <= 0",
        "action_taken": "Remove row from main modelling sample.",
        "reason_for_rule": (
            "Non-positive BerRating values may represent rare high-renewable/export "
            "edge cases or DEAP artefacts. They are excluded because they are rare "
            "edge cases and not central to identifying high energy retrofit priority."
        ),
        "audit_evidence": "Outlier audit counted negative/non-positive BER edge cases.",
        "key_paper_or_method_support": "Transparent scope definition and sensitivity-aware cleaning.",
        "dissertation_note": "Do not describe these values too strongly as impossible.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_04_remove_co2_negative",
        "variable": "co2rating",
        "threshold_or_condition": "CO2Rating < 0",
        "action_taken": "Remove row from main modelling sample.",
        "reason_for_rule": (
            "Negative CO2Rating values may represent rare high-renewable/export "
            "edge cases or DEAP artefacts. They are excluded because they are rare "
            "edge cases and not central to identifying high emissions retrofit priority."
        ),
        "audit_evidence": "Outlier audit counted negative CO2Rating records.",
        "key_paper_or_method_support": "Transparent scope definition and sensitivity-aware cleaning.",
        "dissertation_note": "Report as a scope decision, not a claim about impossibility.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_05_remove_ber_gt_1500",
        "variable": "berrating",
        "threshold_or_condition": "BerRating > 1500",
        "action_taken": "Remove row.",
        "reason_for_rule": "Extreme target values can distort EDA and model training.",
        "audit_evidence": "Target/outlier audit created BER high-tail records and rule counts.",
        "key_paper_or_method_support": "Distributional outlier screening.",
        "dissertation_note": "Threshold should be sensitivity-tested later.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_06_remove_co2_gt_500",
        "variable": "co2rating",
        "threshold_or_condition": "CO2Rating > 500",
        "action_taken": "Remove row.",
        "reason_for_rule": "Extreme emissions target values can distort EDA and model training.",
        "audit_evidence": "Target/outlier audit created CO2 high-tail records and rule counts.",
        "key_paper_or_method_support": "Distributional outlier screening.",
        "dissertation_note": "Threshold should be sensitivity-tested later.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_07_remove_floor_area_nonpositive",
        "variable": "groundfloorarea_sq_m",
        "threshold_or_condition": "GroundFloorArea(sq m) <= 0",
        "action_taken": "Remove row.",
        "reason_for_rule": "Non-positive floor area is outside the main domestic dwelling sample.",
        "audit_evidence": "Outlier audit includes floor-area rule counts.",
        "key_paper_or_method_support": "Building-stock plausibility screening.",
        "dissertation_note": "Report count even where no rows are removed.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_08_remove_floor_area_gt_1000",
        "variable": "groundfloorarea_sq_m",
        "threshold_or_condition": "GroundFloorArea(sq m) > 1000",
        "action_taken": "Remove row.",
        "reason_for_rule": "Very large areas are rare and unlikely to represent normal domestic dwellings.",
        "audit_evidence": "Outlier audit found an extreme floor-area upper tail.",
        "key_paper_or_method_support": "Residential-sample scope definition.",
        "dissertation_note": "Treat as v2 main-sample threshold and sensitivity-test later.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_09_remove_future_construction_year",
        "variable": "year_of_construction",
        "threshold_or_condition": "Year_of_Construction > 2026",
        "action_taken": "Remove row.",
        "reason_for_rule": "Future construction years are invalid for the project timeline.",
        "audit_evidence": "Outlier audit found a small number of future construction years.",
        "key_paper_or_method_support": "Temporal validity screening.",
        "dissertation_note": "Required before construction-age feature engineering.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_10_remove_invalid_assessment_year",
        "variable": "date_of_assessment; assessment_year",
        "threshold_or_condition": "Assessment date missing/unparseable, assessment_year < 2009, or assessment_year > 2026",
        "action_taken": "Remove row.",
        "reason_for_rule": "Assessment dates are needed for reliable time features and temporal EDA.",
        "audit_evidence": "v1 cleaning identified invalid assessment years before EDA.",
        "key_paper_or_method_support": "Temporal validity screening and data lineage.",
        "dissertation_note": "Cleaned v2 keeps valid years 2009-2026.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_11_set_uvalues_implausible_missing",
        "variable": "uvaluewall; uvalueroof; uvaluefloor; uvaluewindow",
        "threshold_or_condition": "UValueWall/Roof/Floor < 0 or > 3; UValueWindow < 0 or > 6",
        "action_taken": "Set value to missing; keep row.",
        "reason_for_rule": "Suspect predictor values should not remove otherwise usable target records.",
        "audit_evidence": "Outlier audit found small U-value implausible tails.",
        "key_paper_or_method_support": "Missingness-aware predictor cleaning.",
        "dissertation_note": "Full technical model can use these fields cautiously after cleaning.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_12_set_hs_eff_gt_1000_missing",
        "variable": "hsmainsystemefficiency",
        "threshold_or_condition": "HSMainSystemEfficiency > 1000",
        "action_taken": "Set value to missing; keep row.",
        "reason_for_rule": "Extreme predictor values are sanitised without deleting valid target records.",
        "audit_evidence": "Outlier audit showed many values above 100, so v2 only sanitises extreme >1000 values.",
        "key_paper_or_method_support": "Domain-aware predictor cleaning.",
        "dissertation_note": "Heating efficiency >100 is retained unless extremely high.",
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_13_set_wh_eff_gt_1000_missing",
        "variable": "whmainsystemeff",
        "threshold_or_condition": "WHMainSystemEff > 1000",
        "action_taken": "Set value to missing; keep row.",
        "reason_for_rule": "Extreme predictor values are sanitised without deleting valid target records.",
        "audit_evidence": "Outlier audit showed many values above 100, so v2 only sanitises extreme >1000 values.",
        "key_paper_or_method_support": "Domain-aware predictor cleaning.",
        "dissertation_note": "Water-heating efficiency >100 is retained unless extremely high.",
        "sensitivity_check_needed": "yes",
    },
]


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root when needed."""
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def display_path(path: Path) -> str:
    """Return a compact project-relative path when possible."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def ensure_output_dirs() -> None:
    """Create output directories used by this cleaning step."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)


def validate_input_file(input_file: Path) -> None:
    """Confirm the canonical parquet exists before loading."""
    if not input_file.exists():
        raise FileNotFoundError(f"Canonical parquet not found: {input_file}")
    if not input_file.is_file():
        raise FileNotFoundError(f"Input path is not a file: {input_file}")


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


def standardise_column_names(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rename every column to snake_case and return a mapping table."""
    rename_map: dict[str, str] = {}
    seen: dict[str, int] = {}
    mapping_rows: list[dict[str, Any]] = []

    for position, original_column in enumerate(frame.columns, start=1):
        clean_name = snake_case(str(original_column))
        seen[clean_name] = seen.get(clean_name, 0) + 1
        if seen[clean_name] > 1:
            clean_name = f"{clean_name}_{seen[clean_name]}"

        rename_map[original_column] = clean_name
        mapping_rows.append(
            {
                "column_position": position,
                "original_column_name": original_column,
                "clean_column_name": clean_name,
            }
        )

    return frame.rename(columns=rename_map), pd.DataFrame(mapping_rows)


def ensure_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Ensure required working columns exist, using missing values if absent."""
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
    """Coerce listed numeric columns when present."""
    for column in NUMERIC_COLUMNS_TO_COERCE:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def normalise_date_string(source: pd.Series) -> pd.Series:
    """Normalise whitespace in date strings and mark blank placeholders missing."""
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


def parse_or_verify_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Create consistent v2 assessment date fields and temporal flags."""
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

    if parsed_source is not None:
        parsed = pd.to_datetime(parsed_source, errors="coerce")
    else:
        parsed = pd.to_datetime(
            frame["date_of_assessment_raw"],
            format="%b %d %Y %I:%M%p",
            errors="coerce",
        )

    reparsed_from_raw = pd.to_datetime(
        frame["date_of_assessment_raw"],
        format="%b %d %Y %I:%M%p",
        errors="coerce",
    )
    frame["date_of_assessment"] = parsed.fillna(reparsed_from_raw)
    frame["assessment_year"] = frame["date_of_assessment"].dt.year.astype("Int64")
    frame["flag_assessment_year_invalid"] = (
        frame["date_of_assessment"].isna()
        | frame["assessment_year"].lt(2009).fillna(False)
        | frame["assessment_year"].gt(2026).fillna(False)
    )
    frame["flag_after_ber_scale_change"] = (
        frame["date_of_assessment"].gt(BER_SCALE_CHANGE_DATE).fillna(False)
    )
    return frame


def add_cleaning_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Create v2 cleaning flags before exclusions."""
    frame["flag_existing_rating"] = frame["typeofrating"].eq("Existing").fillna(False)
    frame["flag_ber_missing"] = frame["berrating"].isna()
    frame["flag_co2_missing"] = frame["co2rating"].isna()
    frame["flag_ber_nonpositive"] = frame["berrating"].le(0).fillna(False)
    frame["flag_co2_negative"] = frame["co2rating"].lt(0).fillna(False)
    frame["flag_ber_extreme_high"] = frame["berrating"].gt(1500).fillna(False)
    frame["flag_co2_extreme_high"] = frame["co2rating"].gt(500).fillna(False)
    frame["flag_floor_area_nonpositive"] = (
        frame["groundfloorarea_sq_m"].le(0).fillna(False)
    )
    frame["flag_floor_area_extreme_high"] = (
        frame["groundfloorarea_sq_m"].gt(1000).fillna(False)
    )
    frame["flag_future_construction_year"] = (
        frame["year_of_construction"].gt(2026).fillna(False)
    )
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
    frame["flag_hs_eff_extreme"] = (
        frame["hsmainsystemefficiency"].gt(1000).fillna(False)
    )
    frame["flag_wh_eff_extreme"] = frame["whmainsystemeff"].gt(1000).fillna(False)
    frame["data_quality_issue_count"] = frame[QUALITY_ISSUE_FLAGS].sum(axis=1)
    return frame


def add_log_row(
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    step_name: str,
    rows_before: int,
    rows_after: int,
    reason: str,
) -> None:
    """Append one row to the cleaning log."""
    rows_removed = rows_before - rows_after
    percent_removed = (rows_removed / rows_before * 100) if rows_before else 0.0
    cleaning_log.append(
        {
            "step_number": step_number,
            "step_name": step_name,
            "rows_before": rows_before,
            "rows_removed": rows_removed,
            "rows_after": rows_after,
            "percent_removed": round(percent_removed, 6),
            "reason": reason,
        }
    )


def apply_filter_step(
    frame: pd.DataFrame,
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    step_name: str,
    keep_mask: pd.Series,
    reason: str,
) -> pd.DataFrame:
    """Apply one row-exclusion rule and log it."""
    rows_before = len(frame)
    filtered = frame.loc[keep_mask.fillna(False)].copy()
    rows_after = len(filtered)
    add_log_row(cleaning_log, step_number, step_name, rows_before, rows_after, reason)
    return filtered


def apply_set_missing_step(
    frame: pd.DataFrame,
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    step_name: str,
    masks_by_column: dict[str, pd.Series],
    reason: str,
) -> pd.DataFrame:
    """Set suspect predictor values to missing without removing rows."""
    rows_before = len(frame)
    cells_set_to_missing = 0

    for column, mask in masks_by_column.items():
        clean_mask = mask.fillna(False)
        cells_set_to_missing += int(clean_mask.sum())
        frame.loc[clean_mask, column] = pd.NA

    rows_after = len(frame)
    add_log_row(
        cleaning_log,
        step_number,
        step_name,
        rows_before,
        rows_after,
        f"{reason} Cells set to missing: {cells_set_to_missing:,}.",
    )
    return frame


def apply_cleaning_rules(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply v2 cleaning and exclusion rules in the requested order."""
    cleaning_log: list[dict[str, Any]] = []

    frame = apply_filter_step(
        frame, cleaning_log, 1, "Keep existing ratings",
        frame["flag_existing_rating"], "Keep TypeofRating == Existing."
    )
    frame = apply_filter_step(
        frame, cleaning_log, 2, "Remove missing target values",
        ~(frame["flag_ber_missing"] | frame["flag_co2_missing"]),
        "Remove rows with missing BerRating or CO2Rating.",
    )
    frame = apply_filter_step(
        frame, cleaning_log, 3, "Remove non-positive BER ratings",
        ~frame["flag_ber_nonpositive"],
        "Remove rows with BerRating <= 0 from the main retrofit-need modelling sample.",
    )
    frame = apply_filter_step(
        frame, cleaning_log, 4, "Remove negative CO2 ratings",
        ~frame["flag_co2_negative"],
        "Remove rows with CO2Rating < 0 from the main emissions-priority modelling sample.",
    )
    frame = apply_filter_step(
        frame, cleaning_log, 5, "Remove extreme high BER ratings",
        ~frame["flag_ber_extreme_high"], "Remove rows with BerRating > 1500."
    )
    frame = apply_filter_step(
        frame, cleaning_log, 6, "Remove extreme high CO2 ratings",
        ~frame["flag_co2_extreme_high"], "Remove rows with CO2Rating > 500."
    )
    frame = apply_filter_step(
        frame, cleaning_log, 7, "Remove non-positive floor area",
        ~frame["flag_floor_area_nonpositive"],
        "Remove rows with GroundFloorArea(sq m) <= 0.",
    )
    frame = apply_filter_step(
        frame, cleaning_log, 8, "Remove extreme high floor area",
        ~frame["flag_floor_area_extreme_high"],
        "Remove rows with GroundFloorArea(sq m) > 1000.",
    )
    frame = apply_filter_step(
        frame, cleaning_log, 9, "Remove future construction years",
        ~frame["flag_future_construction_year"],
        "Remove rows with Year_of_Construction > 2026.",
    )
    frame = apply_filter_step(
        frame, cleaning_log, 10, "Remove invalid assessment years",
        ~frame["flag_assessment_year_invalid"],
        "Remove rows with missing/unparseable assessment date, assessment_year < 2009, or assessment_year > 2026.",
    )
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
        "Set U-values outside v2 plausibility thresholds to missing rather than removing rows.",
    )
    frame = apply_set_missing_step(
        frame,
        cleaning_log,
        12,
        "Set extreme heating efficiency to missing",
        {"hsmainsystemefficiency": frame["flag_hs_eff_extreme"]},
        "Set HSMainSystemEfficiency > 1000 to missing rather than removing rows.",
    )
    frame = apply_set_missing_step(
        frame,
        cleaning_log,
        13,
        "Set extreme water heating efficiency to missing",
        {"whmainsystemeff": frame["flag_wh_eff_extreme"]},
        "Set WHMainSystemEff > 1000 to missing rather than removing rows.",
    )

    return frame, pd.DataFrame(cleaning_log)


def add_engineered_variables(frame: pd.DataFrame) -> pd.DataFrame:
    """Create v2 engineered variables for EDA and later modelling."""
    frame["construction_age"] = frame["assessment_year"] - frame["year_of_construction"]

    frame["construction_period"] = pd.cut(
        frame["year_of_construction"],
        bins=[float("-inf"), 1900, 1945, 1979, 1994, 2006, 2012, 2021, float("inf")],
        labels=[
            "pre_1900",
            "1900_1944",
            "1945_1978",
            "1979_1993",
            "1994_2005",
            "2006_2011",
            "2012_2020",
            "2021_plus",
        ],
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
    frame["is_solid_fuel_heating"] = fuel.str.contains(
        "solid|coal|peat|wood|biomass|smokeless|anthracite", case=False, na=False, regex=True
    )
    frame["is_biomass_heating"] = fuel.str.contains(
        "wood|biomass|pellet|chips", case=False, na=False, regex=True
    )

    frame["uncertainty_penalty"] = frame[UNCERTAINTY_VALUE_COLUMNS].isna().sum(axis=1)
    frame["uncertainty_penalty"] += frame["flag_assessment_year_invalid"].astype(int)
    frame["temporal_sensitivity_flag_count"] = frame["flag_after_ber_scale_change"].astype(int)
    return frame


def value_counts_table(frame: pd.DataFrame, column_name: str, output_name: str) -> pd.DataFrame:
    """Create a value-count table with percentages."""
    counts = (
        frame[column_name]
        .fillna("<MISSING>")
        .value_counts(dropna=False)
        .rename_axis(output_name)
        .reset_index(name="count")
    )
    denominator = len(frame)
    counts["percent"] = counts["count"].div(denominator).mul(100).round(6) if denominator else 0.0
    return counts


def heating_fuel_counts_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Create counts for main space and water heating fuel."""
    tables = []
    for column_name in ["mainspaceheatingfuel", "mainwaterheatingfuel"]:
        table = value_counts_table(frame, column_name, "fuel")
        table.insert(0, "fuel_column", column_name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def clean_sample_summary_table(frame: pd.DataFrame, starting_rows: int, final_rows: int) -> pd.DataFrame:
    """Create the requested v2 cleaned sample summary."""
    scale_change_count = int(frame["flag_after_ber_scale_change"].sum())
    scale_change_percent = (scale_change_count / final_rows * 100) if final_rows else 0.0
    percent_retained = (final_rows / starting_rows * 100) if starting_rows else 0.0

    summary_rows = [
        ("starting_rows", starting_rows),
        ("final_cleaned_rows", final_rows),
        ("percent_retained", round(percent_retained, 6)),
        ("column_count", len(frame.columns)),
        ("median_berrating", frame["berrating"].median()),
        ("mean_berrating", frame["berrating"].mean()),
        ("median_co2rating", frame["co2rating"].median()),
        ("mean_co2rating", frame["co2rating"].mean()),
        ("median_groundfloorarea_sq_m", frame["groundfloorarea_sq_m"].median()),
        ("mean_groundfloorarea_sq_m", frame["groundfloorarea_sq_m"].mean()),
        ("min_assessment_year", frame["assessment_year"].min()),
        ("max_assessment_year", frame["assessment_year"].max()),
        ("flag_after_ber_scale_change_count", scale_change_count),
        ("flag_after_ber_scale_change_percent", round(scale_change_percent, 6)),
        ("mean_uncertainty_penalty", frame["uncertainty_penalty"].mean()),
    ]
    return pd.DataFrame(summary_rows, columns=["metric", "value"])


def classify_feature(feature_name: str) -> dict[str, str]:
    """Classify one feature for the v2 feature group inventory."""
    targets = {"berrating", "co2rating", "energyrating"}
    restricted = {
        "countyname",
        "dwellingtypedescr",
        "construction_period",
        "year_of_construction",
        "groundfloorarea_sq_m",
        "mainspaceheatingfuel",
        "mainwaterheatingfuel",
        "ventilationmethod",
        "assessment_year",
        "purposeofrating",
    }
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

    if feature_name in targets:
        group = "targets"
        leakage = "high"
        restricted_use = "no"
        full_use = "no"
        clustering = "no"
        note = "Target or rating outcome; do not use as predictor."
    elif feature_name in restricted:
        group = "restricted_screening_features"
        leakage = "medium" if feature_name == "purposeofrating" else "low"
        restricted_use = "sensitivity" if feature_name == "purposeofrating" else "yes"
        full_use = "yes"
        clustering = "yes"
        note = "Low-information observable feature." if feature_name != "purposeofrating" else "Use only in sensitivity checks."
    elif feature_name in high_leakage_exact or feature_name.startswith(high_leakage_prefixes):
        group = "high_leakage_exclude_from_predictive_models"
        leakage = "high"
        restricted_use = "no"
        full_use = "no"
        clustering = "no"
        note = "Direct or near-direct BER calculation output; exclude from predictive feature sets."
    elif any(term in feature_name for term in technical_terms):
        group = "full_technical_explanatory_features"
        leakage = "medium"
        restricted_use = "no"
        full_use = "yes"
        clustering = "yes"
        note = "Detailed BER technical input; interpret cautiously in full technical model."
    elif feature_name in {"uncertainty_penalty", "flag_after_ber_scale_change"}:
        group = "priority_score_features"
        leakage = "low"
        restricted_use = "no"
        full_use = "yes"
        clustering = "yes"
        note = "Derived transparency/sensitivity feature."
    else:
        group = "other_canonical_fields"
        leakage = "medium"
        restricted_use = "no"
        full_use = "sensitivity"
        clustering = "sensitivity"
        note = "Review before modelling."

    return {
        "feature_name": feature_name,
        "feature_group": group,
        "use_in_restricted_screening_model": restricted_use,
        "use_in_full_technical_explanatory_model": full_use,
        "use_in_clustering": clustering,
        "use_in_priority_score": "yes" if feature_name in priority else "no",
        "leakage_risk": leakage,
        "note": note,
    }


def feature_group_inventory_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Create feature-use inventory for all cleaned v2 columns."""
    rows = [classify_feature(column) for column in frame.columns]
    return pd.DataFrame(rows)


def cleaning_rationale_table() -> pd.DataFrame:
    """Create the v2 cleaning rationale table."""
    return pd.DataFrame(CLEANING_RATIONALE_ROWS, columns=CLEANING_RATIONALE_COLUMNS)


def write_notes(
    path: Path,
    input_file: Path,
    output_paths: dict[str, Path],
    starting_rows: int,
    final_rows: int,
    scale_change_count: int,
    scale_change_percent: float,
    output_columns: int,
) -> None:
    """Write v2 cleaning notes for dissertation traceability."""
    percent_retained = (final_rows / starting_rows * 100) if starting_rows else 0.0
    output_lines = [f"- `{display_path(path)}`" for path in output_paths.values()]

    notes = "\n".join(
        [
            "# Cleaning V2 Notes",
            "",
            "## Context",
            "",
            "Cleaned dataset v2 was created from the canonical all-column Parquet "
            "extract rather than the earlier narrow selected extract. This keeps "
            "future EDA, cleaning, modelling, SHAP, clustering, and sensitivity "
            "analysis from being locked into the pre-EDA v1 column subset.",
            "",
            "No raw Excel file was modified, no model was built, and no charts were created.",
            "",
            "## How V2 Differs From V1",
            "",
            "- V2 starts from `data/interim/ber_canonical_all_columns.parquet`.",
            "- V2 preserves all canonical raw columns plus helper and engineered fields.",
            "- V2 adds `feature_group_inventory_v2.csv` to document restricted, "
            "technical, high-leakage, clustering, and priority-score uses.",
            "- V2 keeps post-2026 BER display-scale-change records but flags them "
            "for later sensitivity analysis.",
            "",
            "## Run Summary",
            "",
            f"- Input file: `{display_path(input_file)}`",
            f"- Starting rows: {starting_rows:,}",
            f"- Final cleaned rows: {final_rows:,}",
            f"- Percent retained: {percent_retained:.6f}%",
            f"- Output columns: {output_columns:,}",
            f"- `flag_after_ber_scale_change` records: {scale_change_count:,} "
            f"({scale_change_percent:.6f}%)",
            "",
            "## Methodology Correction",
            "",
            "`BerRating` and `CO2Rating` are BER/DEAP-calculated outputs. Models "
            "using detailed BER technical inputs may reconstruct the calculation "
            "logic rather than provide independent prediction. V2 therefore "
            "supports two later model types: a restricted low-information screening "
            "model and a full technical explanatory model.",
            "",
            "High-leakage variables are flagged because they directly or indirectly "
            "encode BER calculation outputs. They should not be used as ordinary "
            "predictors in the restricted screening model.",
            "",
            "Detailed BER variables such as U-values, efficiencies, geometry, "
            "ventilation, and system fields may be used in the full technical "
            "model, but results should be interpreted as explanation of BER/DEAP "
            "relationships rather than independent prediction of real-world energy use.",
            "",
            "## Scale-Change Handling",
            "",
            "Records after the 2026 BER display-scale change are retained in v2, "
            "but `flag_after_ber_scale_change` marks them for later sensitivity "
            "analysis. EDA can use the full cleaned v2 dataset, while modelling "
            "feature selection must respect leakage-risk categories.",
            "",
            "## Outputs",
            "",
            *output_lines,
            "",
        ]
    )
    path.write_text(notes, encoding="utf-8")


def create_clean_dataset_v2(input_file: Path = INPUT_FILE) -> dict[str, Any]:
    """Create and save cleaned existing-dwelling dataset v2."""
    validate_input_file(input_file)
    ensure_output_dirs()

    print(f"Loading canonical parquet: {input_file}")
    frame = pd.read_parquet(input_file)
    starting_rows = len(frame)
    print(f"Starting row count: {starting_rows:,}")

    frame, mapping_table = standardise_column_names(frame)
    mapping_table.to_csv(OUTPUT_PATHS["column_mapping"], index=False)

    frame = ensure_columns(frame, CORE_REQUIRED_COLUMNS)
    frame = clean_text_columns(frame)
    frame = coerce_numeric_columns(frame)
    frame = parse_or_verify_dates(frame)
    frame = add_cleaning_flags(frame)
    frame, cleaning_log = apply_cleaning_rules(frame)
    frame = add_engineered_variables(frame)

    final_rows = len(frame)
    percent_retained = (final_rows / starting_rows * 100) if starting_rows else 0.0
    scale_change_count = int(frame["flag_after_ber_scale_change"].sum())
    scale_change_percent = (scale_change_count / final_rows * 100) if final_rows else 0.0

    frame.to_parquet(OUTPUT_PATHS["cleaned_parquet"], index=False)
    frame.head(CSV_SAMPLE_ROWS).to_csv(OUTPUT_PATHS["cleaned_csv_sample"], index=False)
    cleaning_log.to_csv(OUTPUT_PATHS["cleaning_log"], index=False)
    cleaning_rationale_table().to_csv(OUTPUT_PATHS["cleaning_rationale"], index=False)
    clean_sample_summary_table(frame, starting_rows, final_rows).to_csv(
        OUTPUT_PATHS["clean_sample_summary"], index=False
    )
    value_counts_table(frame, "energyrating", "energyrating").to_csv(
        OUTPUT_PATHS["energy_rating_counts"], index=False
    )
    value_counts_table(frame, "dwellingtypedescr", "dwellingtypedescr").to_csv(
        OUTPUT_PATHS["dwelling_type_counts"], index=False
    )
    heating_fuel_counts_table(frame).to_csv(OUTPUT_PATHS["heating_fuel_counts"], index=False)
    feature_group_inventory_table(frame).to_csv(
        OUTPUT_PATHS["feature_group_inventory"], index=False
    )
    write_notes(
        path=OUTPUT_PATHS["notes"],
        input_file=input_file,
        output_paths=OUTPUT_PATHS,
        starting_rows=starting_rows,
        final_rows=final_rows,
        scale_change_count=scale_change_count,
        scale_change_percent=scale_change_percent,
        output_columns=len(frame.columns),
    )

    print(f"Final cleaned row count: {final_rows:,}")
    print(f"Total percent retained: {percent_retained:.6f}%")
    print(f"Number of output columns: {len(frame.columns):,}")
    print(
        "flag_after_ber_scale_change records: "
        f"{scale_change_count:,} ({scale_change_percent:.6f}%)"
    )
    print(f"Feature group inventory: {OUTPUT_PATHS['feature_group_inventory']}")
    print(f"Cleaning notes: {OUTPUT_PATHS['notes']}")

    return {
        "starting_rows": starting_rows,
        "final_rows": final_rows,
        "percent_retained": percent_retained,
        "output_columns": len(frame.columns),
        "scale_change_count": scale_change_count,
        "scale_change_percent": scale_change_percent,
        "output_paths": OUTPUT_PATHS,
        "cleaning_log": cleaning_log,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create cleaned BER dataset v2 from the canonical all-column Parquet extract."
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=str(INPUT_FILE),
        help="Path to data/interim/ber_canonical_all_columns.parquet.",
    )
    return parser.parse_args()


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    create_clean_dataset_v2(resolve_project_path(args.input_file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
