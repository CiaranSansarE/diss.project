"""Create the first cleaned BER modelling dataset for existing dwellings.

This script starts from the selected audit parquet extract, not the raw Excel
workbook. It creates transparent cleaning flags, applies simple exclusions,
records a cleaning log, engineers early modelling features, and saves the v1
cleaned dataset without building any machine learning model.
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "interim" / "ber_selected_audit.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

CLEANED_PARQUET = PROCESSED_DIR / "ber_clean_existing_v1.parquet"
CLEANED_SAMPLE_CSV = PROCESSED_DIR / "ber_clean_existing_v1_sample_50000.csv"
CSV_SAMPLE_ROWS = 50_000

EXPECTED_INPUT_COLUMNS = [
    "CountyName",
    "DwellingTypeDescr",
    "Year_of_Construction",
    "TypeofRating",
    "EnergyRating",
    "BerRating",
    "CO2Rating",
    "GroundFloorArea(sq m)",
    "MainSpaceHeatingFuel",
    "MainWaterHeatingFuel",
    "HSMainSystemEfficiency",
    "WHMainSystemEff",
    "UValueWall",
    "UValueRoof",
    "UValueFloor",
    "UValueWindow",
    "VentilationMethod",
    "DateOfAssessment",
    "PurposeOfRating",
]

# Use explicit names so downstream cleaning expressions match the dissertation
# audit notes and avoid ambiguity for compact BER fields such as BerRating.
COLUMN_RENAME_MAP = {
    "CountyName": "countyname",
    "DwellingTypeDescr": "dwellingtypedescr",
    "Year_of_Construction": "year_of_construction",
    "TypeofRating": "typeofrating",
    "EnergyRating": "energyrating",
    "BerRating": "berrating",
    "CO2Rating": "co2rating",
    "GroundFloorArea(sq m)": "groundfloorarea_sq_m",
    "MainSpaceHeatingFuel": "mainspaceheatingfuel",
    "MainWaterHeatingFuel": "mainwaterheatingfuel",
    "HSMainSystemEfficiency": "hsmainsystemefficiency",
    "WHMainSystemEff": "whmainsystemeff",
    "UValueWall": "uvaluewall",
    "UValueRoof": "uvalueroof",
    "UValueFloor": "uvaluefloor",
    "UValueWindow": "uvaluewindow",
    "VentilationMethod": "ventilationmethod",
    "DateOfAssessment": "date_of_assessment_raw",
    "PurposeOfRating": "purposeofrating",
}

NUMERIC_COLUMNS = [
    "year_of_construction",
    "berrating",
    "co2rating",
    "groundfloorarea_sq_m",
    "hsmainsystemefficiency",
    "whmainsystemeff",
    "uvaluewall",
    "uvalueroof",
    "uvaluefloor",
    "uvaluewindow",
]

TEXT_COLUMNS = [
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
    "flag_ber_negative_or_zero",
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

UNCERTAINTY_COLUMNS = [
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
        "reason_for_rule": (
            "The modelling objective is existing residential dwellings, so "
            "new/provisional rating records are outside scope."
        ),
        "audit_evidence": (
            "Selected audit extract includes TypeofRating; cleaning log records "
            "the number removed by this scope restriction."
        ),
        "key_paper_or_method_support": (
            "Cohort definition and target-population restriction before modelling."
        ),
        "dissertation_note": (
            "State explicitly that results apply to existing dwelling ratings only."
        ),
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_02_remove_missing_targets",
        "variable": "berrating; co2rating",
        "threshold_or_condition": "BerRating is missing OR CO2Rating is missing",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Rows without the key target variables cannot support target audit, "
            "priority scoring, or supervised modelling."
        ),
        "audit_evidence": (
            "full_missingness_summary.csv and target_quantile_summary.csv show "
            "target availability before cleaning."
        ),
        "key_paper_or_method_support": (
            "Complete-case requirement for the dependent variable in supervised "
            "learning and transparent preprocessing."
        ),
        "dissertation_note": (
            "Report the percentage of records removed for missing BER or CO2 values."
        ),
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_03_remove_ber_nonpositive",
        "variable": "berrating",
        "threshold_or_condition": "BerRating <= 0",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "A non-positive BER target is not physically meaningful for energy "
            "use intensity in this context."
        ),
        "audit_evidence": (
            "outlier_rule_counts.csv counts BerRating <= 0 through the cleaning "
            "flag flag_ber_negative_or_zero."
        ),
        "key_paper_or_method_support": (
            "Physical plausibility screening before model development."
        ),
        "dissertation_note": "Describe as a hard validity rule rather than an outlier trim.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_04_remove_co2_negative",
        "variable": "co2rating",
        "threshold_or_condition": "CO2Rating < 0",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Negative operational CO2 intensity is implausible for the BER rating "
            "record used here."
        ),
        "audit_evidence": "outlier_rule_counts.csv counts CO2Rating < 0.",
        "key_paper_or_method_support": (
            "Physical plausibility screening before model development."
        ),
        "dissertation_note": "Describe as a hard validity rule rather than an outlier trim.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_05_remove_ber_gt_1500",
        "variable": "berrating",
        "threshold_or_condition": "BerRating > 1500",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Very high BER values may dominate model fitting and likely require "
            "manual inspection before inclusion."
        ),
        "audit_evidence": (
            "target_quantile_summary.csv and extreme_records_ber_high.csv provide "
            "the distribution and highest-record evidence."
        ),
        "key_paper_or_method_support": (
            "Outlier screening using distributional audit and pre-specified "
            "plausibility thresholds."
        ),
        "dissertation_note": (
            "Justify as a conservative v1 threshold and report how many rows it removes."
        ),
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_06_remove_co2_gt_500",
        "variable": "co2rating",
        "threshold_or_condition": "CO2Rating > 500",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Very high CO2 ratings may be data errors or rare records that could "
            "unduly influence target construction."
        ),
        "audit_evidence": (
            "target_quantile_summary.csv and extreme_records_co2_high.csv provide "
            "the distribution and highest-record evidence."
        ),
        "key_paper_or_method_support": (
            "Outlier screening using distributional audit and pre-specified "
            "plausibility thresholds."
        ),
        "dissertation_note": (
            "Compare with a less strict threshold in a sensitivity check if this "
            "rule removes many rows."
        ),
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_07_remove_floor_area_nonpositive",
        "variable": "groundfloorarea_sq_m",
        "threshold_or_condition": "GroundFloorArea(sq m) <= 0",
        "action_taken": "Remove row.",
        "reason_for_rule": "Non-positive floor area is not plausible for a dwelling.",
        "audit_evidence": (
            "outlier_rule_counts.csv counts non-positive floor area records."
        ),
        "key_paper_or_method_support": (
            "Physical plausibility screening for building stock data."
        ),
        "dissertation_note": "Describe as a hard validity rule.",
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_08_remove_floor_area_gt_1000",
        "variable": "groundfloorarea_sq_m",
        "threshold_or_condition": "GroundFloorArea(sq m) > 1000",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Extremely large floor areas are unlikely for typical residential "
            "dwellings and can distort retrofit priority modelling."
        ),
        "audit_evidence": (
            "target_quantile_summary.csv and extreme_records_floor_area_high.csv "
            "show the upper tail."
        ),
        "key_paper_or_method_support": (
            "Pre-specified outlier threshold informed by domain plausibility."
        ),
        "dissertation_note": (
            "Note that this threshold targets implausible or non-typical dwellings, "
            "not ordinary large homes."
        ),
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_09_remove_future_construction_year",
        "variable": "year_of_construction",
        "threshold_or_condition": "Year_of_Construction > 2026",
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Construction years after the current project year are impossible for "
            "historical assessment records."
        ),
        "audit_evidence": (
            "extreme_records_future_years.csv lists records above the future-year "
            "threshold."
        ),
        "key_paper_or_method_support": (
            "Temporal validity rule based on known data collection period."
        ),
        "dissertation_note": (
            "This is a hard data-validity exclusion using the project year 2026."
        ),
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_10_remove_invalid_assessment_year",
        "variable": "date_of_assessment; assessment_year",
        "threshold_or_condition": (
            "assessment date missing OR assessment_year < 2009 OR "
            "assessment_year > 2026"
        ),
        "action_taken": "Remove row.",
        "reason_for_rule": (
            "Assessment dates outside the known project window break temporal "
            "features such as construction_age and can introduce impossible EDA "
            "timelines."
        ),
        "audit_evidence": (
            "clean_sample_summary_v1.csv previously showed max_assessment_year "
            "of 2703 and 3 future assessment-year rows."
        ),
        "key_paper_or_method_support": (
            "Temporal validity screening before feature engineering and EDA."
        ),
        "dissertation_note": (
            "Explain that invalid assessment dates were removed before EDA so "
            "age-based features use plausible assessment years only."
        ),
        "sensitivity_check_needed": "no",
    },
    {
        "rule_id": "step_11_set_uvalues_implausible_missing",
        "variable": "uvaluewall; uvalueroof; uvaluefloor; uvaluewindow",
        "threshold_or_condition": (
            "UValueWall < 0 or > 3; UValueRoof < 0 or > 3; "
            "UValueFloor < 0 or > 3; UValueWindow < 0 or > 6"
        ),
        "action_taken": "Set implausible values to missing; keep row.",
        "reason_for_rule": (
            "Fabric values are important predictors, but implausible values should "
            "not drive exclusions when target variables remain valid."
        ),
        "audit_evidence": (
            "target_quantile_summary.csv and outlier_rule_counts.csv show U-value "
            "tail behaviour."
        ),
        "key_paper_or_method_support": (
            "Missing-indicator and transparent preprocessing approach for suspect "
            "predictor values."
        ),
        "dissertation_note": (
            "Rows are retained and uncertainty_penalty captures missing or suspect "
            "predictor information."
        ),
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_12_set_hs_eff_gt_1000_missing",
        "variable": "hsmainsystemefficiency",
        "threshold_or_condition": "HSMainSystemEfficiency > 1000",
        "action_taken": "Set value to missing; keep row.",
        "reason_for_rule": (
            "Extremely high heating-system efficiency values are not reliable as "
            "raw predictors but should not remove otherwise usable target records."
        ),
        "audit_evidence": (
            "target_quantile_summary.csv shows heating efficiency distribution."
        ),
        "key_paper_or_method_support": (
            "Predictor cleaning by setting implausible values to missing rather "
            "than deleting valid target records."
        ),
        "dissertation_note": (
            "Values above 100 are not automatically removed because some BER "
            "system-efficiency fields may reflect adjustment conventions or "
            "high-efficiency technologies; only the extreme >1000 threshold is "
            "sanitised in v1."
        ),
        "sensitivity_check_needed": "yes",
    },
    {
        "rule_id": "step_13_set_wh_eff_gt_1000_missing",
        "variable": "whmainsystemeff",
        "threshold_or_condition": "WHMainSystemEff > 1000",
        "action_taken": "Set value to missing; keep row.",
        "reason_for_rule": (
            "Extremely high water-heating efficiency values are not reliable as "
            "raw predictors but should not remove otherwise usable target records."
        ),
        "audit_evidence": (
            "target_quantile_summary.csv shows water-heating efficiency distribution."
        ),
        "key_paper_or_method_support": (
            "Predictor cleaning by setting implausible values to missing rather "
            "than deleting valid target records."
        ),
        "dissertation_note": (
            "Values above 100 are not automatically removed because some BER "
            "system-efficiency fields may reflect adjustment conventions or "
            "high-efficiency technologies; only the extreme >1000 threshold is "
            "sanitised in v1."
        ),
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


def fallback_snake_case(column_name: str) -> str:
    """Create a conservative fallback snake_case name for unexpected columns."""
    name = column_name.strip()
    name = re.sub(r"[^0-9A-Za-z]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_").lower()


def validate_input_file(input_file: Path) -> None:
    """Confirm the selected audit parquet exists before loading."""
    if not input_file.exists():
        raise FileNotFoundError(f"Input parquet not found: {input_file}")
    if not input_file.is_file():
        raise FileNotFoundError(f"Input path is not a file: {input_file}")


def validate_expected_columns(frame: pd.DataFrame) -> None:
    """Fail early if required selected audit columns are absent."""
    missing_columns = [
        column for column in EXPECTED_INPUT_COLUMNS if column not in frame.columns
    ]
    if missing_columns:
        raise ValueError(
            "Input parquet is missing expected columns: " + ", ".join(missing_columns)
        )


def standardise_column_names(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rename columns and return the column mapping table."""
    rename_map: dict[str, str] = {}
    seen_clean_names: dict[str, int] = {}
    mapping_rows: list[dict[str, Any]] = []

    for position, original_column in enumerate(frame.columns, start=1):
        clean_column = COLUMN_RENAME_MAP.get(
            original_column, fallback_snake_case(str(original_column))
        )
        seen_clean_names[clean_column] = seen_clean_names.get(clean_column, 0) + 1
        if seen_clean_names[clean_column] > 1:
            clean_column = f"{clean_column}_{seen_clean_names[clean_column]}"

        rename_map[original_column] = clean_column
        mapping_rows.append(
            {
                "column_position": position,
                "original_column_name": original_column,
                "clean_column_name": clean_column,
            }
        )

    return frame.rename(columns=rename_map), pd.DataFrame(mapping_rows)


def clean_text_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace and convert empty strings to missing values."""
    for column in TEXT_COLUMNS:
        frame[column] = frame[column].astype("string").str.strip()
        frame[column] = frame[column].mask(frame[column].eq(""), pd.NA)
    return frame


def coerce_numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce expected numeric fields using pandas' safe numeric parser."""
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def parse_assessment_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise and strictly parse BER assessment dates.

    The upstream selected-audit parquet may already hold DateOfAssessment as a
    timestamp. In that case, format it back to the BER-style date string before
    strict parsing so the same rule is applied consistently.
    """
    source = frame["date_of_assessment_raw"]

    if pd.api.types.is_datetime64_any_dtype(source):
        raw_date_string = source.dt.strftime("%b %d %Y %I:%M%p").astype("string")
    else:
        raw_date_string = source.astype("string")

    cleaned_date_string = (
        raw_date_string.str.replace(r"\s+", " ", regex=True).str.strip()
    )
    cleaned_date_string = cleaned_date_string.mask(
        cleaned_date_string.isna()
        | cleaned_date_string.eq("")
        | cleaned_date_string.str.lower().isin({"nat", "nan", "none"})
    )

    frame["date_of_assessment_raw"] = cleaned_date_string
    frame["date_of_assessment"] = pd.to_datetime(
        cleaned_date_string,
        format="%b %d %Y %I:%M%p",
        errors="coerce",
    )
    frame["assessment_year"] = frame["date_of_assessment"].dt.year.astype("Int64")
    return frame


def add_cleaning_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Create all pre-exclusion cleaning flags requested for v1."""
    frame["flag_existing_rating"] = frame["typeofrating"].eq("Existing").fillna(False)
    frame["flag_ber_missing"] = frame["berrating"].isna()
    frame["flag_co2_missing"] = frame["co2rating"].isna()
    frame["flag_ber_negative_or_zero"] = frame["berrating"].le(0).fillna(False)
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
    frame["flag_assessment_date_missing"] = frame["date_of_assessment"].isna()
    frame["flag_assessment_year_before_2009"] = (
        frame["assessment_year"].lt(2009).fillna(False)
    )
    frame["flag_assessment_year_after_2026"] = (
        frame["assessment_year"].gt(2026).fillna(False)
    )
    frame["flag_assessment_year_invalid"] = (
        frame["flag_assessment_date_missing"]
        | frame["flag_assessment_year_before_2009"]
        | frame["flag_assessment_year_after_2026"]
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
    """Apply one row-exclusion step and record it."""
    rows_before = len(frame)
    filtered = frame.loc[keep_mask].copy()
    rows_after = len(filtered)
    add_log_row(
        cleaning_log=cleaning_log,
        step_number=step_number,
        step_name=step_name,
        rows_before=rows_before,
        rows_after=rows_after,
        reason=reason,
    )
    return filtered


def apply_set_missing_step(
    frame: pd.DataFrame,
    cleaning_log: list[dict[str, Any]],
    step_number: int,
    step_name: str,
    masks_by_column: dict[str, pd.Series],
    reason: str,
) -> pd.DataFrame:
    """Set implausible values to NaN without removing rows."""
    rows_before = len(frame)
    cells_set_to_missing = 0

    for column, mask in masks_by_column.items():
        clean_mask = mask.fillna(False)
        cells_set_to_missing += int(clean_mask.sum())
        frame.loc[clean_mask, column] = pd.NA

    rows_after = len(frame)
    add_log_row(
        cleaning_log=cleaning_log,
        step_number=step_number,
        step_name=step_name,
        rows_before=rows_before,
        rows_after=rows_after,
        reason=f"{reason} Cells set to missing: {cells_set_to_missing:,}.",
    )
    return frame


def apply_cleaning_rules(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply transparent v1 exclusions and missing-value substitutions."""
    cleaning_log: list[dict[str, Any]] = []

    frame = apply_filter_step(
        frame,
        cleaning_log,
        1,
        "Keep existing ratings",
        frame["flag_existing_rating"],
        "Keep TypeofRating == Existing.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        2,
        "Remove missing target values",
        ~(frame["flag_ber_missing"] | frame["flag_co2_missing"]),
        "Remove rows with missing BerRating or CO2Rating.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        3,
        "Remove non-positive BER ratings",
        ~frame["flag_ber_negative_or_zero"],
        "Remove rows with BerRating <= 0.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        4,
        "Remove negative CO2 ratings",
        ~frame["flag_co2_negative"],
        "Remove rows with CO2Rating < 0.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        5,
        "Remove extreme high BER ratings",
        ~frame["flag_ber_extreme_high"],
        "Remove rows with BerRating > 1500.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        6,
        "Remove extreme high CO2 ratings",
        ~frame["flag_co2_extreme_high"],
        "Remove rows with CO2Rating > 500.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        7,
        "Remove non-positive floor area",
        ~frame["flag_floor_area_nonpositive"],
        "Remove rows with GroundFloorArea(sq m) <= 0.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        8,
        "Remove extreme high floor area",
        ~frame["flag_floor_area_extreme_high"],
        "Remove rows with GroundFloorArea(sq m) > 1000.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        9,
        "Remove future construction years",
        ~frame["flag_future_construction_year"],
        "Remove rows with Year_of_Construction > 2026.",
    )
    frame = apply_filter_step(
        frame,
        cleaning_log,
        10,
        "Remove invalid assessment years",
        ~frame["flag_assessment_year_invalid"],
        "Remove rows with missing assessment date, assessment_year < 2009, or assessment_year > 2026.",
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
        "Set U-values below 0 or above v1 thresholds to missing rather than removing rows.",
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
    """Create transparent v1 features for later modelling."""
    frame["construction_age"] = (
        frame["assessment_year"] - frame["year_of_construction"]
    )

    construction_bins = [
        float("-inf"),
        1900,
        1945,
        1979,
        1994,
        2006,
        2012,
        2021,
        float("inf"),
    ]
    construction_labels = [
        "pre_1900",
        "1900_1944",
        "1945_1978",
        "1979_1993",
        "1994_2005",
        "2006_2011",
        "2012_2020",
        "2021_plus",
    ]
    frame["construction_period"] = pd.cut(
        frame["year_of_construction"],
        bins=construction_bins,
        labels=construction_labels,
        right=False,
    )

    floor_area_bins = [float("-inf"), 50, 80, 120, 180, 300, float("inf")]
    floor_area_labels = [
        "under_50",
        "50_80",
        "80_120",
        "120_180",
        "180_300",
        "300_plus",
    ]
    frame["floor_area_band"] = pd.cut(
        frame["groundfloorarea_sq_m"],
        bins=floor_area_bins,
        labels=floor_area_labels,
        right=False,
    )

    heating_fuel = frame["mainspaceheatingfuel"].astype("string")
    frame["is_electric_heating"] = heating_fuel.str.contains(
        "electric", case=False, na=False
    )
    frame["is_oil_heating"] = heating_fuel.str.contains(
        "oil", case=False, na=False
    )
    frame["is_gas_heating"] = heating_fuel.str.contains(
        "gas|lpg", case=False, na=False, regex=True
    )
    frame["is_solid_fuel_heating"] = heating_fuel.str.contains(
        "solid|coal|peat|wood|biomass", case=False, na=False, regex=True
    )

    # The cleaning steps above set implausible U-values and extreme efficiencies
    # to missing, so a missing count now captures missing-or-implausible inputs.
    frame["uncertainty_penalty"] = frame[UNCERTAINTY_COLUMNS].isna().sum(axis=1)

    return frame


def value_counts_table(
    frame: pd.DataFrame,
    column_name: str,
    output_column_name: str,
) -> pd.DataFrame:
    """Create a value-count table with percentages."""
    counts = (
        frame[column_name]
        .fillna("<MISSING>")
        .value_counts(dropna=False)
        .rename_axis(output_column_name)
        .reset_index(name="count")
    )
    denominator = len(frame)
    counts["percent"] = (
        counts["count"].div(denominator).mul(100).round(6) if denominator else 0.0
    )
    return counts


def heating_fuel_counts_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Create value counts for space and water heating fuel columns."""
    tables = []
    for column_name in ["mainspaceheatingfuel", "mainwaterheatingfuel"]:
        table = value_counts_table(frame, column_name, "fuel")
        table.insert(0, "fuel_column", column_name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def cleaning_rationale_table() -> pd.DataFrame:
    """Create the dissertation-facing rationale table for v1 cleaning rules."""
    return pd.DataFrame(
        CLEANING_RATIONALE_ROWS,
        columns=CLEANING_RATIONALE_COLUMNS,
    )


def clean_sample_summary_table(
    frame: pd.DataFrame,
    starting_rows: int,
    final_rows: int,
) -> pd.DataFrame:
    """Create a compact summary table for the cleaned v1 sample."""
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
        (
            "future_assessment_year_rows_after_cleaning",
            int(frame["assessment_year"].gt(2026).sum()),
        ),
        (
            "invalid_assessment_year_rows_after_cleaning",
            int(frame["flag_assessment_year_invalid"].sum()),
        ),
        ("mean_uncertainty_penalty", frame["uncertainty_penalty"].mean()),
    ]
    return pd.DataFrame(summary_rows, columns=["metric", "value"])


def write_notes(
    path: Path,
    input_file: Path,
    output_paths: dict[str, Path],
    starting_rows: int,
    final_rows: int,
    cleaning_log: pd.DataFrame,
    invalid_assessment_year_rows_after_cleaning: int,
) -> None:
    """Write brief notes describing cleaning v1."""
    percent_retained = (final_rows / starting_rows * 100) if starting_rows else 0.0
    output_lines = [f"- `{display_path(output_path)}`" for output_path in output_paths.values()]
    log_lines = [
        (
            f"- Step {row.step_number}: {row.step_name}; "
            f"removed {int(row.rows_removed):,} rows "
            f"({row.percent_removed:.4f}%)."
        )
        for row in cleaning_log.itertuples(index=False)
    ]

    notes = "\n".join(
        [
            "# Cleaning V1 Notes",
            "",
            "## Context",
            "",
            (
                "This script creates the first cleaned modelling dataset for "
                "existing residential dwellings in the SEAI BER Research Tool "
                "dataset. It starts from the selected audit parquet extract and "
                "does not read or modify the raw Excel workbook."
            ),
            "",
            "No machine learning model is built in this step.",
            "",
            "## Run Summary",
            "",
            f"- Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Input file: `{display_path(input_file)}`",
            f"- Starting rows: {starting_rows:,}",
            f"- Final cleaned rows: {final_rows:,}",
            f"- Percent retained: {percent_retained:.6f}%",
            "",
            "## Cleaning Steps",
            "",
            *log_lines,
            "",
            "## Rule Rationale",
            "",
            "- Existing dwellings only: non-existing ratings are outside the "
            "dissertation cohort, so Step 1 defines the modelling population.",
            "- Target validity: rows with missing BER/CO2, non-positive BER, "
            "negative CO2, or extreme target values are removed because they "
            "would undermine target construction and EDA.",
            "- Floor area validity: non-positive floor area is physically invalid; "
            "floor area above 1,000 sq m is treated as outside the v1 residential "
            "modelling scope based on the outlier audit.",
            "- Temporal validity: construction years and assessment years after "
            "2026 are impossible for this project timeline. Assessment years "
            "before 2009 or failed assessment-date parses are also removed so "
            "`construction_age` and EDA timelines are meaningful.",
            "- Predictor sanitisation: implausible U-values and extreme system "
            "efficiencies are set to missing rather than causing row removal "
            "because the target values can still be usable and the missingness is "
            "captured by `uncertainty_penalty`.",
            "- Heating efficiency above 100 is not automatically removed because "
            "these fields may include BER adjustment conventions or high-efficiency "
            "systems; v1 only sanitises the much more extreme >1000 values.",
            "- Cleaning rules are based on the audit evidence saved in the earlier "
            "outlier tables and should be sensitivity-tested before final modelling.",
            "",
            "## Outputs",
            "",
            *output_lines,
            "",
            "## Notes For Modelling",
            "",
            "- Cleaning flags are retained for auditability.",
            "- U-values and extreme system efficiencies are set to missing rather "
            "than used as row-exclusion criteria.",
            "- `uncertainty_penalty` counts missing or implausible values across "
            "the selected fabric, efficiency, heating fuel, and ventilation fields.",
            f"- Invalid assessment-year rows remaining after cleaning: "
            f"{invalid_assessment_year_rows_after_cleaning:,}.",
            "- Review this v1 cleaning log before deriving the final retrofit "
            "prioritisation target.",
            "",
        ]
    )
    path.write_text(notes, encoding="utf-8")


def create_clean_dataset(input_file: Path = INPUT_FILE) -> dict[str, Any]:
    """Create and save the v1 cleaned existing-dwelling dataset."""
    validate_input_file(input_file)
    ensure_output_dirs()

    print(f"Loading selected audit parquet: {input_file}")
    frame = pd.read_parquet(input_file)
    validate_expected_columns(frame)

    starting_rows = len(frame)
    print(f"Starting row count: {starting_rows:,}")

    frame, mapping_table = standardise_column_names(frame)
    mapping_path = TABLES_DIR / "column_name_mapping_v1.csv"
    mapping_table.to_csv(mapping_path, index=False)

    frame = clean_text_columns(frame)
    frame = coerce_numeric_columns(frame)
    frame = parse_assessment_dates(frame)

    frame = add_cleaning_flags(frame)
    frame, cleaning_log = apply_cleaning_rules(frame)
    frame = add_engineered_variables(frame)

    final_rows = len(frame)
    percent_retained = (final_rows / starting_rows * 100) if starting_rows else 0.0
    invalid_assessment_year_rows_after_cleaning = int(
        frame["flag_assessment_year_invalid"].sum()
    )

    output_paths = {
        "column_name_mapping": mapping_path,
        "cleaned_parquet": CLEANED_PARQUET,
        "cleaned_csv_sample": CLEANED_SAMPLE_CSV,
        "cleaning_log": TABLES_DIR / "cleaning_log_v1.csv",
        "cleaning_rationale": TABLES_DIR / "cleaning_rationale_v1.csv",
        "clean_sample_summary": TABLES_DIR / "clean_sample_summary_v1.csv",
        "energy_rating_counts": TABLES_DIR / "clean_energy_rating_counts_v1.csv",
        "dwelling_type_counts": TABLES_DIR / "clean_dwelling_type_counts_v1.csv",
        "heating_fuel_counts": TABLES_DIR / "clean_heating_fuel_counts_v1.csv",
        "notes": NOTES_DIR / "cleaning_v1_notes.md",
    }

    frame.to_parquet(output_paths["cleaned_parquet"], index=False)
    frame.head(CSV_SAMPLE_ROWS).to_csv(output_paths["cleaned_csv_sample"], index=False)
    cleaning_log.to_csv(output_paths["cleaning_log"], index=False)
    cleaning_rationale_table().to_csv(output_paths["cleaning_rationale"], index=False)
    clean_sample_summary_table(frame, starting_rows, final_rows).to_csv(
        output_paths["clean_sample_summary"], index=False
    )
    value_counts_table(frame, "energyrating", "energyrating").to_csv(
        output_paths["energy_rating_counts"], index=False
    )
    value_counts_table(frame, "dwellingtypedescr", "dwellingtypedescr").to_csv(
        output_paths["dwelling_type_counts"], index=False
    )
    heating_fuel_counts_table(frame).to_csv(
        output_paths["heating_fuel_counts"], index=False
    )
    write_notes(
        path=output_paths["notes"],
        input_file=input_file,
        output_paths=output_paths,
        starting_rows=starting_rows,
        final_rows=final_rows,
        cleaning_log=cleaning_log,
        invalid_assessment_year_rows_after_cleaning=(
            invalid_assessment_year_rows_after_cleaning
        ),
    )

    print(f"Final cleaned row count: {final_rows:,}")
    print(f"Total percent retained: {percent_retained:.6f}%")
    print("Cleaning log summary:")
    print(cleaning_log.to_string(index=False))
    print("Saved outputs:")
    for label, output_path in output_paths.items():
        print(f"- {label}: {output_path}")

    return {
        "starting_rows": starting_rows,
        "final_rows": final_rows,
        "percent_retained": percent_retained,
        "output_paths": output_paths,
        "cleaning_log": cleaning_log,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Create BER cleaned existing-dwelling modelling dataset v1."
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=str(INPUT_FILE),
        help="Path to data/interim/ber_selected_audit.parquet.",
    )
    return parser.parse_args()


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    create_clean_dataset(resolve_project_path(args.input_file))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
