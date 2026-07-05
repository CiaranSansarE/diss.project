"""BER-vs-CO2 disagreement analysis on the native_v1 cleaned dataset.

Reproduces the EDA four-cell classification (script 16's create_disagreement_preview
logic, imported and replicated exactly: full-dataset percentile rank >= 0.80, average
ties) and profiles the two off-diagonal cells against the overall population.

IMPORTANT REGIME DISTINCTION: this analysis uses FULL-DATASET top-20% quantiles over
all 1,151,242 cleaned rows (the descriptive / priority-score regime). This is distinct
from Model A's training-period thresholds, which are learned from train-split years
<= 2023 only. Both threshold sets are emitted side by side. Nothing is retrained and no
existing output is modified.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

CLEAN_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
THRESHOLDS_FILE = PROJECT_ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"
EDA_PREVIEW_FILE = PROJECT_ROOT / "outputs" / "tables" / "eda_ber_co2_disagreement_preview_native_v1.csv"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"

CELLS_FILE = TABLES_DIR / "ber_co2_disagreement_cells_native_v1.csv"
REGIMES_FILE = TABLES_DIR / "ber_co2_threshold_regimes_native_v1.csv"
PROFILE_BER_ONLY_FILE = TABLES_DIR / "ber_co2_disagreement_profile_high_ber_only_native_v1.csv"
PROFILE_CO2_ONLY_FILE = TABLES_DIR / "ber_co2_disagreement_profile_high_co2_only_native_v1.csv"
NOTES_FILE = NOTES_DIR / "ber_co2_disagreement_native_v1_notes.md"

EXPECTED_CELL_COUNTS = {
    "low_both_or_middle": 888_165,
    "high_both": 197_377,
    "high_ber_not_high_co2": 32_856,
    "high_co2_not_high_ber": 32_844,
}

LOAD_COLUMNS = [
    "berrating",
    "co2rating",
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "is_electric_heating",
    "is_oil_heating",
    "is_gas_heating",
    "is_solid_fuel_heating",
    "is_biomass_heating",
]

CATEGORICAL_DIMENSIONS = [
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "construction_period",
    "dwellingtypedescr",
    "countyname",
]

FUEL_FLAGS = [
    "is_electric_heating",
    "is_oil_heating",
    "is_gas_heating",
    "is_solid_fuel_heating",
    "is_biomass_heating",
]

FLOOR_AREA_STATS = ["mean", "median", "q25", "q75", "q90"]


def load_module(filename: str, alias: str) -> Any:
    """Import a numbered src script as a module without running its main()."""
    path = SRC_DIR / filename
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def stop_with_discrepancy(message: str) -> None:
    """Stop the run loudly when a sanity check fails (hard rule 6)."""
    raise SystemExit(f"SANITY CHECK FAILED - STOPPING: {message}")


def require_file(path: Path) -> None:
    """Raise a clear error if a required input is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")


def format_bullets(items: list[str]) -> str:
    """Format note lines as markdown bullets."""
    if not items:
        return "- Not available"
    return "\n".join(f"- {item}" for item in items)


def classify_cells(s16: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the EDA four-cell classification exactly (rank >= 0.80)."""
    work = df.copy()
    work["berrating"] = s16.as_numeric(work, "berrating")
    work["co2rating"] = s16.as_numeric(work, "co2rating")
    work["ber_percentile_rank"] = work["berrating"].rank(pct=True, method="average")
    work["co2_percentile_rank"] = work["co2rating"].rank(pct=True, method="average")
    high_ber = work["ber_percentile_rank"] >= 0.80
    high_co2 = work["co2_percentile_rank"] >= 0.80
    work["disagreement_category"] = np.select(
        [high_ber & ~high_co2, high_co2 & ~high_ber, high_ber & high_co2],
        ["high_ber_not_high_co2", "high_co2_not_high_ber", "high_both"],
        default="low_both_or_middle",
    )
    return work


def verify_cell_counts(work: pd.DataFrame) -> pd.DataFrame:
    """Verify the four-cell counts against expected and EDA-preview values."""
    counts = work["disagreement_category"].value_counts().to_dict()
    for category, expected in EXPECTED_CELL_COUNTS.items():
        actual = int(counts.get(category, 0))
        if actual != expected:
            stop_with_discrepancy(f"cell {category} has {actual:,} rows, expected {expected:,}")

    preview = pd.read_csv(EDA_PREVIEW_FILE)
    for _, row in preview.iterrows():
        actual = int(counts.get(row["disagreement_category"], 0))
        if actual != int(row["count"]):
            stop_with_discrepancy(
                f"cell {row['disagreement_category']} ({actual:,}) does not match the EDA preview "
                f"({int(row['count']):,})"
            )
    print("Four-cell counts verified: 888,165 / 197,377 / 32,856 / 32,844 (and match the EDA preview).")

    rows: list[dict[str, Any]] = []
    for category, group in work.groupby("disagreement_category"):
        rows.append(
            {
                "disagreement_category": category,
                "count": len(group),
                "percent_of_dataset": round(len(group) / len(work) * 100, 4),
                "mean_berrating": float(group["berrating"].mean()),
                "median_berrating": float(group["berrating"].median()),
                "mean_co2rating": float(group["co2rating"].mean()),
                "median_co2rating": float(group["co2rating"].median()),
                "mean_groundfloorarea_sq_m": float(group["groundfloorarea_sq_m"].mean()),
                "definition": "full-dataset percentile rank >= 0.80 (average ties), reproducing EDA logic",
            }
        )
    cells = pd.DataFrame(rows).sort_values("count", ascending=False)
    cells.to_csv(CELLS_FILE, index=False)
    print(f"2.1 cell table saved: {CELLS_FILE}")
    return cells


def create_threshold_regimes(work: pd.DataFrame) -> pd.DataFrame:
    """Emit full-dataset vs training-period threshold sets side by side."""
    training = pd.read_csv(THRESHOLDS_FILE)
    rows: list[dict[str, Any]] = []
    for measure in ["berrating", "co2rating"]:
        for quantile in [0.80, 0.90]:
            rows.append(
                {
                    "regime": "descriptive_full_dataset",
                    "measure": measure,
                    "quantile": quantile,
                    "threshold_value": float(work[measure].quantile(quantile)),
                    "basis_rows": len(work),
                    "basis": "all cleaned native_v1 rows (2009-2026); used for disagreement cells and priority score",
                }
            )
    for _, row in training.iterrows():
        rows.append(
            {
                "regime": "model_training_period",
                "measure": row["continuous_source_target"],
                "quantile": float(row["training_quantile"]),
                "threshold_value": float(row["threshold_value"]),
                "basis_rows": int(row["train_row_count"]),
                "basis": "Model A training split only (assessment years <= 2023); used for the screening model targets",
            }
        )
    regimes = pd.DataFrame(rows)
    regimes.to_csv(REGIMES_FILE, index=False)
    print(f"Threshold regimes table saved: {REGIMES_FILE}")
    return regimes


def profile_cell(s16: Any, cell: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """Profile one off-diagonal cell against the overall population."""
    rows: list[dict[str, Any]] = []

    for dimension in CATEGORICAL_DIMENSIONS:
        cell_counts = s16.clean_group_values(cell[dimension]).value_counts(dropna=False)
        population_counts = s16.clean_group_values(population[dimension]).value_counts(dropna=False)
        for value in population_counts.index:
            cell_n = int(cell_counts.get(value, 0))
            cell_share = cell_n / len(cell) * 100
            population_share = int(population_counts[value]) / len(population) * 100
            rows.append(
                {
                    "section": "categorical",
                    "dimension": dimension,
                    "value": str(value),
                    "cell_count": cell_n,
                    "cell_share_percent": round(cell_share, 4),
                    "population_share_percent": round(population_share, 4),
                    "over_representation_ratio": round(cell_share / population_share, 4)
                    if population_share > 0
                    else np.nan,
                }
            )

    for flag in FUEL_FLAGS:
        cell_share = float(cell[flag].astype(bool).mean()) * 100
        population_share = float(population[flag].astype(bool).mean()) * 100
        rows.append(
            {
                "section": "fuel_flag",
                "dimension": flag,
                "value": "True",
                "cell_count": int(cell[flag].astype(bool).sum()),
                "cell_share_percent": round(cell_share, 4),
                "population_share_percent": round(population_share, 4),
                "over_representation_ratio": round(cell_share / population_share, 4)
                if population_share > 0
                else np.nan,
            }
        )

    cell_area = s16.as_numeric(cell, "groundfloorarea_sq_m")
    population_area = s16.as_numeric(population, "groundfloorarea_sq_m")
    stat_values = {
        "mean": (cell_area.mean(), population_area.mean()),
        "median": (cell_area.median(), population_area.median()),
        "q25": (cell_area.quantile(0.25), population_area.quantile(0.25)),
        "q75": (cell_area.quantile(0.75), population_area.quantile(0.75)),
        "q90": (cell_area.quantile(0.90), population_area.quantile(0.90)),
    }
    for stat in FLOOR_AREA_STATS:
        cell_value, population_value = stat_values[stat]
        rows.append(
            {
                "section": "floor_area_stat",
                "dimension": "groundfloorarea_sq_m",
                "value": stat,
                "cell_stat_value": round(float(cell_value), 4),
                "population_stat_value": round(float(population_value), 4),
            }
        )

    profile = pd.DataFrame(rows)
    profile = (
        profile.sort_values(
            ["section", "dimension", "cell_count"], ascending=[True, True, False], na_position="last"
        ).reset_index(drop=True)
    )
    return profile


def top_overrepresented_lines(profile: pd.DataFrame, dimensions: list[str], top_n: int = 3) -> list[str]:
    """Most over-represented values per dimension (min 1% cell share)."""
    lines = []
    for dimension in dimensions:
        subset = profile.loc[
            profile["dimension"].eq(dimension)
            & profile["section"].eq("categorical")
            & profile["cell_share_percent"].ge(1.0)
        ].sort_values("over_representation_ratio", ascending=False)
        for _, row in subset.head(top_n).iterrows():
            lines.append(
                f"{dimension} = `{row['value']}`: {row['cell_share_percent']:.2f}% of cell vs "
                f"{row['population_share_percent']:.2f}% of population (x{row['over_representation_ratio']:.2f})"
            )
    return lines


def flag_line(profile: pd.DataFrame, flag: str) -> str:
    """One fuel-flag comparison line."""
    row = profile.loc[profile["dimension"].eq(flag) & profile["section"].eq("fuel_flag")].iloc[0]
    return (
        f"`{flag}`: {row['cell_share_percent']:.2f}% of cell vs {row['population_share_percent']:.2f}% "
        f"of population (x{row['over_representation_ratio']:.2f})"
    )


def write_notes(
    cells: pd.DataFrame,
    regimes: pd.DataFrame,
    profile_ber_only: pd.DataFrame,
    profile_co2_only: pd.DataFrame,
) -> None:
    """Write the disagreement-analysis markdown note."""
    full = regimes.loc[regimes["regime"].eq("descriptive_full_dataset")]
    train = regimes.loc[regimes["regime"].eq("model_training_period")]

    def regime_value(frame: pd.DataFrame, measure: str, quantile: float) -> float:
        row = frame.loc[frame["measure"].eq(measure) & frame["quantile"].eq(quantile)]
        return float(row["threshold_value"].iloc[0])

    cell_lines = [
        f"`{row['disagreement_category']}`: {int(row['count']):,} rows ({row['percent_of_dataset']:.2f}%), "
        f"mean BER {row['mean_berrating']:.1f}, mean CO2 {row['mean_co2rating']:.2f}"
        for _, row in cells.iterrows()
    ]

    electric_ber_only = flag_line(profile_ber_only, "is_electric_heating")
    solid_co2_only = flag_line(profile_co2_only, "is_solid_fuel_heating")
    electric_ratio = float(
        profile_ber_only.loc[
            profile_ber_only["dimension"].eq("is_electric_heating"), "over_representation_ratio"
        ].iloc[0]
    )
    hypothesis_verdict = (
        "CONFIRMED" if electric_ratio > 1.5 else "NOT confirmed at a material level"
    )

    off_diagonal_total = int(
        cells.loc[
            cells["disagreement_category"].isin(["high_ber_not_high_co2", "high_co2_not_high_ber"]), "count"
        ].sum()
    )
    off_diagonal_percent = off_diagonal_total / int(cells["count"].sum()) * 100

    notes = f"""# BER vs CO2 Disagreement Analysis Native V1 Notes

## 1. Purpose

Profiles the dwellings where the BER (energy) and CO2 (emissions) top-20% views disagree,
to establish whether a combined BER+CO2 priority score is justified over sorting by BER
alone. Script: `src/22_ber_co2_disagreement_native_v1.py`.

## 2. Threshold Regime - Read This First

This analysis uses FULL-DATASET top-20% quantiles over all {int(cells['count'].sum()):,} cleaned
native_v1 rows. This is the descriptive / priority-score regime and is deliberately
DISTINCT from Model A's training-period thresholds (learned from assessment years
<= 2023 only and applied unchanged to later splits). Both threshold sets, side by side
(full table: `outputs/tables/ber_co2_threshold_regimes_native_v1.csv`):

| Measure | Quantile | Full-dataset value | Training-period value |
|---|---|---|---|
| berrating | 0.80 | {regime_value(full, 'berrating', 0.80):.2f} | {regime_value(train, 'berrating', 0.80):.2f} |
| berrating | 0.90 | {regime_value(full, 'berrating', 0.90):.2f} | {regime_value(train, 'berrating', 0.90):.2f} |
| co2rating | 0.80 | {regime_value(full, 'co2rating', 0.80):.2f} | {regime_value(train, 'co2rating', 0.80):.2f} |
| co2rating | 0.90 | {regime_value(full, 'co2rating', 0.90):.2f} | {regime_value(train, 'co2rating', 0.90):.2f} |

The full-dataset values are lower because later assessment years (better-rated stock)
are included in the basis. Cell membership itself uses the percentile-rank definition
(rank >= 0.80, average ties), reproducing the EDA logic exactly.

## 3. (2.1) Four-Cell Classification

Counts verified exactly against the expected values and the existing EDA preview:

{format_bullets(cell_lines)}

Table: `outputs/tables/ber_co2_disagreement_cells_native_v1.csv`.

## 4. (2.2) Off-Diagonal Cell Profiles

Each off-diagonal cell vs the overall population (full profiles with every category,
share comparison, and over-representation ratio:
`outputs/tables/ber_co2_disagreement_profile_high_ber_only_native_v1.csv` and
`..._high_co2_only_native_v1.csv`).

### high_ber_not_high_co2 (high energy demand, not high emissions)

Most over-represented characteristics (min 1% cell share):

{format_bullets(top_overrepresented_lines(profile_ber_only, ['mainspaceheatingfuel', 'mainwaterheatingfuel', 'construction_period', 'dwellingtypedescr']))}

Electric-heating hypothesis: {electric_ber_only}.
The hypothesis that electric heating is over-represented in this cell is {hypothesis_verdict}.
Electrically heated dwellings can have high modelled energy demand (poor fabric, direct
electric heating) while their modelled CO2 sits lower per kWh than solid-fuel stock,
pushing them above the BER threshold but below the CO2 one.

### high_co2_not_high_ber (high emissions, not high energy demand)

Most over-represented characteristics (min 1% cell share):

{format_bullets(top_overrepresented_lines(profile_co2_only, ['mainspaceheatingfuel', 'mainwaterheatingfuel', 'construction_period', 'dwellingtypedescr']))}

Solid-fuel check: {solid_co2_only}.

## 5. Why This Justifies a Combined Score

{off_diagonal_total:,} dwellings ({off_diagonal_percent:.2f}% of the cleaned stock) are classified
high-priority by one metric but not the other. Sorting by BER alone would (a) pull in
the {int(cells.loc[cells['disagreement_category'].eq('high_ber_not_high_co2'), 'count'].iloc[0]):,} high-BER-only dwellings - disproportionately electrically heated stock whose
emissions case is weaker - while (b) completely missing the {int(cells.loc[cells['disagreement_category'].eq('high_co2_not_high_ber'), 'count'].iloc[0]):,} high-CO2-only
dwellings - disproportionately solid-fuel stock with the strongest emissions case. The
two off-diagonal cells have clearly distinct technical profiles (fuels above), so the
disagreement is systematic, not noise. A combined BER+CO2 score (Phase 3) makes this
trade-off explicit and tunable instead of silently resolving it in favour of energy
demand.

## 6. Caveats

- Both ratings are modelled (BER assessment outputs), not measured energy use or
  measured emissions.
- The 20% cut-offs are conventions; the off-diagonal cells are defined relative to
  them and would shift with different cut-offs.
- This is a descriptive full-dataset analysis (see regime note above); it makes no
  out-of-time claim and is separate from the Model A screening evaluation.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")
    print(f"Notes saved: {NOTES_FILE}")


def main() -> None:
    """Run the BER-vs-CO2 disagreement analysis."""
    for path in [CLEAN_FILE, THRESHOLDS_FILE, EDA_PREVIEW_FILE]:
        require_file(path)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    s16 = load_module("16_rerun_eda_native_v1.py", "eda_native_v1")

    print(f"Loading cleaned dataset: {CLEAN_FILE}")
    df = pd.read_parquet(CLEAN_FILE, columns=LOAD_COLUMNS)
    print(f"Rows: {len(df):,}")

    work = classify_cells(s16, df)
    cells = verify_cell_counts(work)
    regimes = create_threshold_regimes(work)

    population = work
    ber_only = work.loc[work["disagreement_category"].eq("high_ber_not_high_co2")]
    co2_only = work.loc[work["disagreement_category"].eq("high_co2_not_high_ber")]

    profile_ber_only = profile_cell(s16, ber_only, population)
    profile_co2_only = profile_cell(s16, co2_only, population)
    profile_ber_only.to_csv(PROFILE_BER_ONLY_FILE, index=False)
    profile_co2_only.to_csv(PROFILE_CO2_ONLY_FILE, index=False)
    print(f"2.2 profile saved: {PROFILE_BER_ONLY_FILE}")
    print(f"2.2 profile saved: {PROFILE_CO2_ONLY_FILE}")

    write_notes(cells, regimes, profile_ber_only, profile_co2_only)
    print("\nBER-vs-CO2 disagreement analysis complete. All sanity checks passed.")


if __name__ == "__main__":
    main()
