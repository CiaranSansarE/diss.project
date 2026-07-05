"""Transparent technical priority score for the native_v1 cleaned dataset.

Score definition (implemented exactly as documented):
- r_ber  = percentile rank of observed berrating over the full cleaned dataset (0-1)
- r_co2  = percentile rank of observed co2rating over the full cleaned dataset (0-1)
- priority_score = w * r_ber + (1 - w) * r_co2, baseline w = 0.5
- priority_band  = quintiles of priority_score, P1 (top 20%, highest priority) to P5
- Ties: pandas average-rank method (`rank(pct=True, method="average")`)

The score uses OBSERVED cleaned ratings, not Model A predictions, and has no cost,
equity, or income inputs. Sensitivity suite: weight perturbation, percentile-rank vs
min-max basis, outlier-cap interaction (Phase 1 variants), and BER-only comparison.
No existing output is modified.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
CELLS_FILE = PROJECT_ROOT / "outputs" / "tables" / "ber_co2_disagreement_cells_native_v1.csv"
VARIANT_ROWS_TEMPLATE = "outlier_variant_rows_{variant}_native_v1.parquet"
MODEL_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "model_outputs"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
NOTES_DIR = PROJECT_ROOT / "reports" / "notes"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SCORED_PARQUET = PROCESSED_DIR / "ber_priority_score_native_v1.parquet"
BAND_EDGES_FILE = TABLES_DIR / "priority_score_band_edges_native_v1.csv"
BAND_COUNTS_FILE = TABLES_DIR / "priority_score_band_counts_native_v1.csv"
BAND_PROFILES_FILE = TABLES_DIR / "priority_score_band_profiles_native_v1.csv"
SENSITIVITY_FILE = TABLES_DIR / "priority_score_sensitivity_native_v1.csv"
NOTES_FILE = NOTES_DIR / "priority_score_native_v1_notes.md"

BASELINE_WEIGHT = 0.5
WEIGHT_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]
BAND_LABELS_ASCENDING = ["P5", "P4", "P3", "P2", "P1"]
VARIANTS = ["tight", "current", "loose"]

EXPECTED_CLEAN_ROWS = 1_151_242
# From the verified Phase 2 cells: high_both + each off-diagonal cell.
EXPECTED_HIGH_BER_COUNT = 197_377 + 32_856
EXPECTED_HIGH_CO2_COUNT = 197_377 + 32_844

MODEL_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]

PROFILE_DIMENSIONS = [
    "construction_period",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
    "dwellingtypedescr",
    "countyname",
]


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


def percentile_rank(values: pd.Series) -> pd.Series:
    """Percentile rank in (0, 1] with average ties (the documented tie rule)."""
    return pd.to_numeric(values, errors="coerce").rank(pct=True, method="average")


def quintile_bands(score: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """Quintile bands of a score: P1 = top 20% (highest), P5 = bottom 20%."""
    try:
        bands, edges = pd.qcut(score, 5, labels=BAND_LABELS_ASCENDING, retbins=True)
    except ValueError as exc:
        stop_with_discrepancy(f"quintile band edges are not unique: {exc}")
    return bands.astype("string"), edges


def jaccard(set_a: set, set_b: set) -> float:
    """Jaccard overlap of two id sets."""
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else np.nan


def spearman(scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Spearman rank correlation as a float."""
    result = spearmanr(scores_a, scores_b)
    return float(getattr(result, "statistic", result[0]))


def p1_ids(ids: np.ndarray, score: pd.Series) -> set:
    """The P1 (top-quintile) id set for a score series."""
    bands, _edges = quintile_bands(score)
    return set(ids[(bands == "P1").to_numpy()])


def load_scored_dataset() -> pd.DataFrame:
    """Load the cleaned dataset and compute the baseline priority score."""
    columns = MODEL_FEATURES + ["berrating", "co2rating"]
    print(f"Loading cleaned dataset: {CLEAN_FILE}")
    df = pd.read_parquet(CLEAN_FILE, columns=columns)
    if len(df) != EXPECTED_CLEAN_ROWS:
        stop_with_discrepancy(f"cleaned rows {len(df):,} != {EXPECTED_CLEAN_ROWS:,}")
    df["row_id_original"] = df.index

    current_rows_file = MODEL_OUTPUTS_DIR / VARIANT_ROWS_TEMPLATE.format(variant="current")
    current_rows = pd.read_parquet(current_rows_file)
    if len(current_rows) != len(df) or not np.allclose(
        current_rows["berrating"].to_numpy(), df["berrating"].to_numpy()
    ):
        stop_with_discrepancy(
            "current variant row file does not align with the cleaned file; cannot attach canonical_row_id"
        )
    df["canonical_row_id"] = current_rows["canonical_row_id"].to_numpy()

    df["r_ber"] = percentile_rank(df["berrating"])
    df["r_co2"] = percentile_rank(df["co2rating"])
    df["priority_score"] = BASELINE_WEIGHT * df["r_ber"] + (1 - BASELINE_WEIGHT) * df["r_co2"]

    high_ber_count = int((df["r_ber"] >= 0.80).sum())
    high_co2_count = int((df["r_co2"] >= 0.80).sum())
    if high_ber_count != EXPECTED_HIGH_BER_COUNT:
        stop_with_discrepancy(
            f"r_ber >= 0.80 count {high_ber_count:,} != Phase 2 cells {EXPECTED_HIGH_BER_COUNT:,}"
        )
    if high_co2_count != EXPECTED_HIGH_CO2_COUNT:
        stop_with_discrepancy(
            f"r_co2 >= 0.80 count {high_co2_count:,} != Phase 2 cells {EXPECTED_HIGH_CO2_COUNT:,}"
        )
    print("Percentile ranks verified against the Phase 2 disagreement cells (high-BER and high-CO2 counts).")
    return df


def create_band_tables(df: pd.DataFrame, edges: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Band edges, counts, and per-band rating summaries."""
    edge_rows: list[dict[str, Any]] = []
    for index, label in enumerate(BAND_LABELS_ASCENDING):
        edge_rows.append(
            {
                "priority_band": label,
                "band_meaning": "highest priority (top 20% of scores)" if label == "P1" else (
                    "lowest priority (bottom 20% of scores)" if label == "P5" else "middle band"
                ),
                "score_lower_edge": float(edges[index]),
                "score_upper_edge": float(edges[index + 1]),
                "edge_rule": "pandas qcut quintiles; lower edge exclusive, upper inclusive (lowest edge inclusive)",
            }
        )
    band_edges = pd.DataFrame(edge_rows).sort_values("priority_band").reset_index(drop=True)

    count_rows: list[dict[str, Any]] = []
    for label in ["P1", "P2", "P3", "P4", "P5"]:
        band = df.loc[df["priority_band"].eq(label)]
        count_rows.append(
            {
                "priority_band": label,
                "count": len(band),
                "percent_of_dataset": round(len(band) / len(df) * 100, 4),
                "score_min": float(band["priority_score"].min()),
                "score_max": float(band["priority_score"].max()),
                "mean_berrating": float(band["berrating"].mean()),
                "median_berrating": float(band["berrating"].median()),
                "mean_co2rating": float(band["co2rating"].mean()),
                "median_co2rating": float(band["co2rating"].median()),
            }
        )
    band_counts = pd.DataFrame(count_rows)
    return band_edges, band_counts


def create_band_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """Band composition by construction period, fuels, dwelling type, county."""
    rows: list[dict[str, Any]] = []
    population_counts = {
        dimension: df[dimension].astype("object").where(df[dimension].notna(), "Missing").value_counts(dropna=False)
        for dimension in PROFILE_DIMENSIONS
    }
    for label in ["P1", "P2", "P3", "P4", "P5"]:
        band = df.loc[df["priority_band"].eq(label)]
        for dimension in PROFILE_DIMENSIONS:
            values = band[dimension].astype("object").where(band[dimension].notna(), "Missing")
            band_counts = values.value_counts(dropna=False)
            for value in population_counts[dimension].index:
                band_n = int(band_counts.get(value, 0))
                band_share = band_n / len(band) * 100
                population_share = int(population_counts[dimension][value]) / len(df) * 100
                rows.append(
                    {
                        "priority_band": label,
                        "dimension": dimension,
                        "value": str(value),
                        "count": band_n,
                        "percent_of_band": round(band_share, 4),
                        "percent_of_population": round(population_share, 4),
                        "over_representation_ratio": round(band_share / population_share, 4)
                        if population_share > 0
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def weight_sensitivity(df: pd.DataFrame, baseline_p1: set) -> list[dict[str, Any]]:
    """Weight perturbation: Spearman vs baseline and P1 Jaccard."""
    ids = df["row_id_original"].to_numpy()
    baseline_scores = df["priority_score"].to_numpy()
    rows: list[dict[str, Any]] = []
    for weight in WEIGHT_GRID:
        score = weight * df["r_ber"] + (1 - weight) * df["r_co2"]
        rows.append(
            {
                "check": "weight_perturbation",
                "comparison": f"w={weight:.1f}_vs_baseline_w={BASELINE_WEIGHT:.1f}",
                "n_rows": len(df),
                "spearman_vs_baseline": spearman(score.to_numpy(), baseline_scores),
                "p1_jaccard_vs_baseline": jaccard(p1_ids(ids, score), baseline_p1),
            }
        )
    return rows


def basis_sensitivity(df: pd.DataFrame, baseline_p1: set) -> list[dict[str, Any]]:
    """Percentile-rank basis vs min-max-normalised raw-value basis."""
    ids = df["row_id_original"].to_numpy()
    ber = pd.to_numeric(df["berrating"], errors="coerce")
    co2 = pd.to_numeric(df["co2rating"], errors="coerce")
    minmax_ber = (ber - ber.min()) / (ber.max() - ber.min())
    minmax_co2 = (co2 - co2.min()) / (co2.max() - co2.min())
    minmax_score = BASELINE_WEIGHT * minmax_ber + (1 - BASELINE_WEIGHT) * minmax_co2
    return [
        {
            "check": "score_basis",
            "comparison": "minmax_raw_value_vs_percentile_rank (w=0.5 both)",
            "n_rows": len(df),
            "spearman_vs_baseline": spearman(minmax_score.to_numpy(), df["priority_score"].to_numpy()),
            "p1_jaccard_vs_baseline": jaccard(p1_ids(ids, minmax_score), baseline_p1),
        }
    ]


def cap_interaction_sensitivity(df: pd.DataFrame, baseline_p1_canonical: set) -> list[dict[str, Any]]:
    """P1 overlap when the score is rebuilt within each Phase 1 cleaning variant."""
    variant_p1: dict[str, set] = {}
    variant_rows: dict[str, int] = {}
    for variant in VARIANTS:
        path = MODEL_OUTPUTS_DIR / VARIANT_ROWS_TEMPLATE.format(variant=variant)
        frame = pd.read_parquet(path, columns=["canonical_row_id", "berrating", "co2rating"])
        r_ber = percentile_rank(frame["berrating"])
        r_co2 = percentile_rank(frame["co2rating"])
        score = BASELINE_WEIGHT * r_ber + (1 - BASELINE_WEIGHT) * r_co2
        variant_p1[variant] = p1_ids(frame["canonical_row_id"].to_numpy(), score)
        variant_rows[variant] = len(frame)

    if variant_p1["current"] != baseline_p1_canonical:
        stop_with_discrepancy(
            "P1 recomputed within the current variant does not equal the main scored dataset's P1"
        )
    print("Cap-interaction check verified: current-variant P1 equals the main scored P1 exactly.")

    rows: list[dict[str, Any]] = []
    for variant_a, variant_b in [("tight", "current"), ("current", "loose"), ("tight", "loose")]:
        rows.append(
            {
                "check": "outlier_cap_interaction",
                "comparison": f"{variant_a}_vs_{variant_b}",
                "n_rows": f"{variant_rows[variant_a]} vs {variant_rows[variant_b]}",
                "spearman_vs_baseline": np.nan,
                "p1_jaccard_vs_baseline": jaccard(variant_p1[variant_a], variant_p1[variant_b]),
                "detail": "score and bands recomputed within each variant; ids are canonical_row_id",
            }
        )
    return rows


def ber_only_sensitivity(df: pd.DataFrame, baseline_p1: set) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Combined-score P1 vs simply taking the top 20% by berrating."""
    ids = df["row_id_original"].to_numpy()
    ber_top_20 = set(ids[(df["r_ber"] >= 0.80).to_numpy()])
    enters_p1 = len(baseline_p1 - ber_top_20)
    leaves_p1 = len(ber_top_20 - baseline_p1)
    counts = {
        "p1_count": len(baseline_p1),
        "ber_top20_count": len(ber_top_20),
        "in_p1_not_in_ber_top20": enters_p1,
        "in_ber_top20_not_in_p1": leaves_p1,
    }
    row = {
        "check": "ber_only_comparison",
        "comparison": "combined_score_P1_vs_top20_by_berrating",
        "n_rows": len(df),
        "spearman_vs_baseline": spearman(df["r_ber"].to_numpy(), df["priority_score"].to_numpy()),
        "p1_jaccard_vs_baseline": jaccard(ber_top_20, baseline_p1),
        "detail": (
            f"P1 n={counts['p1_count']:,}; BER-top-20% n={counts['ber_top20_count']:,}; "
            f"enter P1 (not in BER-only set) {enters_p1:,}; leave (BER-only set, not P1) {leaves_p1:,}"
        ),
    }
    return [row], counts


def write_notes(
    band_edges: pd.DataFrame,
    band_counts: pd.DataFrame,
    sensitivity: pd.DataFrame,
    ber_only_counts: dict[str, int],
) -> None:
    """Write the priority-score markdown note."""
    edge_lines = [
        f"`{row['priority_band']}`: ({row['score_lower_edge']:.6f}, {row['score_upper_edge']:.6f}]"
        for _, row in band_edges.sort_values("priority_band", ascending=False).iterrows()
    ]
    count_lines = [
        f"`{row['priority_band']}`: {int(row['count']):,} rows ({row['percent_of_dataset']:.2f}%), "
        f"mean BER {row['mean_berrating']:.1f}, mean CO2 {row['mean_co2rating']:.2f}"
        for _, row in band_counts.iterrows()
    ]

    weights = sensitivity.loc[sensitivity["check"].eq("weight_perturbation")]
    weight_lines = [
        f"{row['comparison']}: Spearman {row['spearman_vs_baseline']:.4f}, P1 Jaccard {row['p1_jaccard_vs_baseline']:.4f}"
        for _, row in weights.iterrows()
    ]
    basis = sensitivity.loc[sensitivity["check"].eq("score_basis")].iloc[0]
    caps = sensitivity.loc[sensitivity["check"].eq("outlier_cap_interaction")]
    cap_lines = [
        f"{row['comparison']}: P1 Jaccard {row['p1_jaccard_vs_baseline']:.4f}" for _, row in caps.iterrows()
    ]
    ber_only = sensitivity.loc[sensitivity["check"].eq("ber_only_comparison")].iloc[0]

    min_weight_jaccard = float(weights["p1_jaccard_vs_baseline"].min())
    min_cap_jaccard = float(caps["p1_jaccard_vs_baseline"].min())

    notes = f"""# Technical Priority Score Native V1 Notes

## 1. Purpose and Scope

A transparent, auditable technical priority score over the full cleaned native_v1
dataset ({EXPECTED_CLEAN_ROWS:,} rows), built from OBSERVED cleaned `berrating` and `co2rating`
(not Model A predictions). Script: `src/23_priority_score_native_v1.py`. Scored output:
`data/processed/ber_priority_score_native_v1.parquet`.

## 2. Score Definition (exact)

- `r_ber` = percentile rank of `berrating` over the full cleaned dataset, in (0, 1].
- `r_co2` = percentile rank of `co2rating` over the full cleaned dataset, in (0, 1].
- `priority_score = w * r_ber + (1 - w) * r_co2`, baseline `w = {BASELINE_WEIGHT}`.
- Ties: pandas average-rank method (`rank(pct=True, method="average")`) - tied raw
  values receive the mean of the ranks they span, so identical ratings always receive
  identical scores.
- `priority_band`: quintiles of `priority_score` via `pd.qcut`, labelled P1 (top 20%,
  highest priority) to P5 (bottom 20%).
- This is the same percentile-rank machinery as the Phase 2 disagreement analysis; the
  rank thresholds were verified to reproduce the Phase 2 cell counts exactly.

## 3. Band Edges and Counts

Exact band edges (priority_score scale; full table:
`outputs/tables/priority_score_band_edges_native_v1.csv`):

{format_bullets(edge_lines)}

Band counts and rating summaries
(`outputs/tables/priority_score_band_counts_native_v1.csv`):

{format_bullets(count_lines)}

Band composition by construction period, space/water heating fuel, dwelling type and
county, with over-representation ratios:
`outputs/tables/priority_score_band_profiles_native_v1.csv`.

## 4. Sensitivity Suite

Full table: `outputs/tables/priority_score_sensitivity_native_v1.csv`.

Weight perturbation (w in {{0.3, 0.4, 0.5, 0.6, 0.7}}):

{format_bullets(weight_lines)}

Score basis: min-max-normalised raw values vs percentile ranks (both w=0.5):
Spearman {basis['spearman_vs_baseline']:.4f}, P1 Jaccard {basis['p1_jaccard_vs_baseline']:.4f}. Percentile ranks are kept as the
primary basis because min-max is dominated by the extreme right tail of the raw
ratings, while ranks are invariant to monotone rescaling.

Outlier-cap interaction (score rebuilt within each Phase 1 cleaning variant):

{format_bullets(cap_lines)}

The current-variant P1 was verified to equal the main scored P1 exactly before
comparing across variants.

BER-only comparison: selecting the top 20% by `berrating` alone vs the combined-score
P1 gives Jaccard {ber_only['p1_jaccard_vs_baseline']:.4f}. {ber_only_counts['in_p1_not_in_ber_top20']:,} dwellings enter P1 that a BER-only
sort would exclude, and {ber_only_counts['in_ber_top20_not_in_p1']:,} BER-only selections drop out of P1. This is the
quantified link to the Phase 2 disagreement analysis: the combined score systematically
brings in high-CO2 (solid-fuel/oil) stock and demotes part of the high-BER-only
(electric/gas) stock.

## 5. Stability Summary

The ranking is highly stable: the lowest P1 Jaccard across the weight grid is
{min_weight_jaccard:.4f}, and across outlier-cap variants {min_cap_jaccard:.4f}. The substantive choice is the
BER/CO2 weight w, which is an explicit, tunable policy lever rather than a hidden
modelling decision.

## 6. What This Score Does NOT Claim

- No measured energy use: both inputs are modelled assessment outputs (BER/CO2 ratings).
- No cost-effectiveness: the score says nothing about retrofit cost, feasibility, or
  abatement cost per tonne.
- No equity or income weighting: fuel poverty, tenure, and household income are out of
  scope by design; the score is technical only.
- No dwelling identity: records are assessments in the cleaned dataset; repeated
  assessments of one dwelling cannot be deduplicated in the public data.
- No out-of-time claim: the score is a descriptive ranking of the cleaned stock as
  assessed, distinct from Model A's temporal screening evaluation.
"""
    NOTES_FILE.write_text(notes, encoding="utf-8")
    print(f"Notes saved: {NOTES_FILE}")


def main() -> None:
    """Build the priority score, bands, profiles, and sensitivity suite."""
    require_file(CLEAN_FILE)
    require_file(CELLS_FILE)
    for variant in VARIANTS:
        require_file(MODEL_OUTPUTS_DIR / VARIANT_ROWS_TEMPLATE.format(variant=variant))
    if SCORED_PARQUET.exists():
        stop_with_discrepancy(f"scored parquet already exists, refusing to overwrite: {SCORED_PARQUET}")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_scored_dataset()
    df["priority_band"], edges = quintile_bands(df["priority_score"])

    band_edges, band_counts = create_band_tables(df, edges)
    band_profiles = create_band_profiles(df)

    baseline_p1 = set(df.loc[df["priority_band"].eq("P1"), "row_id_original"].to_numpy())
    baseline_p1_canonical = set(df.loc[df["priority_band"].eq("P1"), "canonical_row_id"].to_numpy())
    expected_p1 = math.ceil(len(df) * 0.20)
    if abs(len(baseline_p1) - expected_p1) > len(df) * 0.005:
        stop_with_discrepancy(
            f"P1 band has {len(baseline_p1):,} rows, more than 0.5pp away from 20% ({expected_p1:,})"
        )

    sensitivity_rows: list[dict[str, Any]] = []
    sensitivity_rows.extend(weight_sensitivity(df, baseline_p1))
    sensitivity_rows.extend(basis_sensitivity(df, baseline_p1))
    sensitivity_rows.extend(cap_interaction_sensitivity(df, baseline_p1_canonical))
    ber_only_rows, ber_only_counts = ber_only_sensitivity(df, baseline_p1)
    sensitivity_rows.extend(ber_only_rows)
    sensitivity = pd.DataFrame(sensitivity_rows)

    output_columns = (
        ["row_id_original", "canonical_row_id"]
        + MODEL_FEATURES
        + ["berrating", "co2rating", "r_ber", "r_co2", "priority_score", "priority_band"]
    )
    df[output_columns].to_parquet(SCORED_PARQUET, index=False)
    print(f"Scored parquet saved: {SCORED_PARQUET} ({len(df):,} rows)")

    band_edges.to_csv(BAND_EDGES_FILE, index=False)
    band_counts.to_csv(BAND_COUNTS_FILE, index=False)
    band_profiles.to_csv(BAND_PROFILES_FILE, index=False)
    sensitivity.to_csv(SENSITIVITY_FILE, index=False)
    print(f"Band edges saved: {BAND_EDGES_FILE}")
    print(f"Band counts saved: {BAND_COUNTS_FILE}")
    print(f"Band profiles saved: {BAND_PROFILES_FILE}")
    print(f"Sensitivity suite saved: {SENSITIVITY_FILE}")

    write_notes(band_edges, band_counts, sensitivity, ber_only_counts)
    print("\nPriority score build complete. All sanity checks passed.")


if __name__ == "__main__":
    main()
