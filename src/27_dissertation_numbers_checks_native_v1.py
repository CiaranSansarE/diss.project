"""Dissertation-numbers support computations (report sections C2, E, F, G1, G2).

C2: recall@20 with/without training-set feature twins for ALL FOUR targets,
    recomputed from the saved test predictions (extends script 19, which
    persisted only the two top-20 targets). Signature logic replicates
    script 19's main_model_signature exactly and is cross-checked against the
    persisted twin summary before use.
E : county composition (pre-1978 share, oil-or-solid share, P1 share) for the
    five highest-P1-share counties vs the national base, from the scored
    priority parquet, cross-checked against county_priority_summary.
F : Jaccard overlaps of top-20% sets (combined P1 / BER-only / CO2-only) and a
    profile of the records the combined score adds over BER-only ranking.
G1: P1 churn counts and Jaccard under alternative weights, cross-checked
    against the persisted priority-score sensitivity CSV.
G2: tie-rule confirmation and the observed value boundaries of the top-20%
    percentile-rank cuts.

No existing output is modified or overwritten.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = PROJECT_ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"
SCORED_FILE = PROJECT_ROOT / "data" / "processed" / "ber_priority_score_native_v1.parquet"
TEST_PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"
TWIN_SUMMARY_FILE = PROJECT_ROOT / "outputs" / "tables" / "duplicate_feature_twin_summary_native_v1.csv"
TWIN_PERFORMANCE_FILE = PROJECT_ROOT / "outputs" / "tables" / "duplicate_feature_twin_model_performance_native_v1.csv"
COUNTY_SUMMARY_FILE = PROJECT_ROOT / "outputs" / "tables" / "county_priority_summary_native_v1.csv"
SENSITIVITY_FILE = PROJECT_ROOT / "outputs" / "tables" / "priority_score_sensitivity_native_v1.csv"

TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
OUT_C2 = TABLES_DIR / "feature_twin_recheck_all_targets_native_v1.csv"
OUT_E = TABLES_DIR / "county_p1_composition_check_native_v1.csv"
OUT_F = TABLES_DIR / "ranking_comparison_combined_vs_single_native_v1.csv"
OUT_F_PROFILE = TABLES_DIR / "ranking_comparison_newly_captured_profile_native_v1.csv"
OUT_G1 = TABLES_DIR / "priority_weight_churn_counts_native_v1.csv"

MAIN_FEATURES = [
    "countyname",
    "dwellingtypedescr",
    "construction_period",
    "groundfloorarea_sq_m",
    "mainspaceheatingfuel",
    "mainwaterheatingfuel",
]
BINARY_TARGETS = [
    "high_ber_top_10_percent",
    "high_ber_top_20_percent",
    "high_co2_top_10_percent",
    "high_co2_top_20_percent",
]
TARGET_COUNTIES = ["Offaly", "Leitrim", "Roscommon", "Tipperary", "Mayo"]
PRE_1978_PERIODS = {"pre_1900", "1900_1944", "1945_1978"}
OIL_REGEX = "heating oil|oil"
SOLID_REGEX = "solid|coal|peat|wood|biomass|smokeless|anthracite"
WEIGHT_GRID = [0.3, 0.4, 0.6, 0.7]
BAND_LABELS_ASCENDING = ["P5", "P4", "P3", "P2", "P1"]


def stop(message: str) -> None:
    raise SystemExit(f"SANITY CHECK FAILED - STOPPING: {message}")


def check_outputs_absent() -> None:
    for path in [OUT_C2, OUT_E, OUT_F, OUT_F_PROFILE, OUT_G1]:
        if path.exists():
            stop(f"output already exists, refusing to overwrite: {path}")


def safe_text(series: pd.Series) -> pd.Series:
    return series.astype("object").where(series.notna(), "Missing").astype(str)


def add_main_signature(df: pd.DataFrame) -> pd.DataFrame:
    """Replicates script 19's main_model_signature construction exactly."""
    df = df.copy()
    rounded = pd.to_numeric(df["groundfloorarea_sq_m"], errors="coerce").round(0)
    df["groundfloorarea_sq_m_rounded"] = rounded.astype("Int64").astype("string").fillna("Missing")
    for column in ["countyname", "dwellingtypedescr", "construction_period",
                   "mainspaceheatingfuel", "mainwaterheatingfuel"]:
        df[column] = safe_text(df[column])
    columns = ["countyname", "dwellingtypedescr", "construction_period",
               "groundfloorarea_sq_m_rounded", "mainspaceheatingfuel", "mainwaterheatingfuel"]
    key = df[columns[0]].astype("string").fillna("Missing")
    for column in columns[1:]:
        key = key.str.cat(df[column].astype("string").fillna("Missing"), sep=" | ")
    df["main_model_signature"] = key.astype("object")
    return df


def recall_precision_at_20(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    n = len(y)
    k = max(1, int(math.ceil(n * 0.20)))
    order = np.argsort(-scores, kind="mergesort")
    captured = int(y[order[:k]].sum())
    total = int(y.sum())
    return (captured / total if total else np.nan, captured / k)


def section_c2() -> pd.DataFrame:
    columns = MAIN_FEATURES + ["assessment_year", "construction_age"]
    base = pd.read_parquet(CLEAN_FILE, columns=columns)
    age = pd.to_numeric(base["construction_age"], errors="coerce")
    base = base.loc[~(age < 0)]
    years = pd.to_numeric(base["assessment_year"], errors="coerce")
    train = base.loc[years <= 2023]
    if len(train) != 855_030:
        stop(f"train split {len(train):,} != 855,030")
    train_keys = set(add_main_signature(train)["main_model_signature"])

    predictions = pd.read_parquet(TEST_PREDICTIONS_FILE)
    predictions = add_main_signature(predictions)
    has_twin = predictions["main_model_signature"].isin(train_keys)

    twin_rate = float(has_twin.mean() * 100)
    summary = pd.read_csv(TWIN_SUMMARY_FILE)
    persisted_rate = float(
        summary.loc[
            summary["signature_type"].eq("main_model_signature") & summary["split"].eq("test"),
            "percent_rows_with_training_set_feature_twin",
        ].iloc[0]
    )
    if abs(twin_rate - persisted_rate) > 0.01:
        stop(f"recomputed test twin rate {twin_rate:.4f}% != persisted {persisted_rate:.4f}%")
    print(f"C2 twin-rate cross-check OK: {twin_rate:.4f}% (persisted {persisted_rate:.4f}%)")

    persisted_perf = pd.read_csv(TWIN_PERFORMANCE_FILE)
    rows: list[dict[str, Any]] = []
    cohorts = {
        "all_test_rows": pd.Series(True, index=predictions.index),
        "test_with_training_set_twin": has_twin,
        "test_without_training_set_twin": ~has_twin,
    }
    for target in BINARY_TARGETS:
        proba_col = f"pred_proba_hgb_{target}"
        if proba_col not in predictions.columns:
            stop(f"missing probability column {proba_col}")
        for cohort_name, mask in cohorts.items():
            sub = predictions.loc[mask]
            y = np.asarray(sub[target]).astype(int)
            scores = np.asarray(sub[proba_col], dtype=float)
            recall20, precision20 = recall_precision_at_20(y, scores)
            rows.append(
                {
                    "target_name": target,
                    "cohort": cohort_name,
                    "n_rows": len(sub),
                    "realised_positive_rate": float(y.mean()),
                    "recall_at_top_20_percent": recall20,
                    "precision_at_top_20_percent": precision20,
                }
            )
            check = persisted_perf.loc[
                persisted_perf["target_name"].eq(target) & persisted_perf["cohort"].eq(cohort_name)
            ]
            if not check.empty:
                persisted = float(check["recall_at_top_20_percent"].iloc[0])
                if abs(recall20 - persisted) > 1e-9:
                    stop(f"C2 recall mismatch {target}/{cohort_name}: {recall20} vs persisted {persisted}")
    result = pd.DataFrame(rows)
    result.to_csv(OUT_C2, index=False)
    print(f"C2 saved: {OUT_C2} (persisted top-20 rows matched exactly)")
    return result


def is_dublin_postal_district(value: str) -> bool:
    return bool(re.fullmatch(r"Dublin\s+\d+[A-Za-z]?", value.strip(), flags=re.IGNORECASE))


def clean_county_for_map(value: str) -> str:
    """Replicates script 24's mapping (county name only)."""
    raw = value.strip()
    raw_lower = raw.lower()
    if raw == "" or raw_lower == "missing":
        return "Missing"
    if is_dublin_postal_district(raw):
        return "Dublin"
    city_to_county = {
        "cork city": "Cork",
        "galway city": "Galway",
        "limerick city": "Limerick",
        "waterford city": "Waterford",
    }
    if raw_lower in city_to_county:
        return city_to_county[raw_lower]
    if raw_lower in {"co. dublin", "county dublin"}:
        return "Dublin"
    cleaned = re.sub(r"^(Co\.|County)\s+", "", raw, flags=re.IGNORECASE).strip()
    return re.sub(r"\s+", " ", cleaned)


def load_scored() -> pd.DataFrame:
    df = pd.read_parquet(SCORED_FILE)
    if len(df) != 1_151_242:
        stop(f"scored rows {len(df):,} != 1,151,242")
    df["county_mapped"] = safe_text(df["countyname"]).map(clean_county_for_map)
    period = safe_text(df["construction_period"])
    fuel = safe_text(df["mainspaceheatingfuel"]).str.lower()
    df["is_pre_1978"] = period.isin(PRE_1978_PERIODS)
    df["is_oil"] = fuel.str.contains(OIL_REGEX, regex=True, na=False)
    df["is_solid"] = fuel.str.contains(SOLID_REGEX, regex=True, na=False)
    df["is_oil_or_solid"] = df["is_oil"] | df["is_solid"]
    df["is_p1"] = df["priority_band"].astype(str).eq("P1")
    return df


def section_e(df: pd.DataFrame) -> pd.DataFrame:
    county_summary = pd.read_csv(COUNTY_SUMMARY_FILE)
    rows: list[dict[str, Any]] = []

    def composition(scope_name: str, frame: pd.DataFrame) -> dict[str, Any]:
        p1 = frame.loc[frame["is_p1"]]
        return {
            "scope": scope_name,
            "assessed_records": len(frame),
            "p1_records": len(p1),
            "p1_share_percent": round(len(p1) / len(frame) * 100, 4),
            "pre_1978_share_all_percent": round(frame["is_pre_1978"].mean() * 100, 4),
            "pre_1978_share_p1_percent": round(p1["is_pre_1978"].mean() * 100, 4),
            "oil_share_all_percent": round(frame["is_oil"].mean() * 100, 4),
            "solid_share_all_percent": round(frame["is_solid"].mean() * 100, 4),
            "oil_or_solid_share_all_percent": round(frame["is_oil_or_solid"].mean() * 100, 4),
            "oil_or_solid_share_p1_percent": round(p1["is_oil_or_solid"].mean() * 100, 4),
        }

    rows.append(composition("NATIONAL (full cleaned dataset)", df))
    for county in TARGET_COUNTIES:
        frame = df.loc[df["county_mapped"].eq(county)]
        if frame.empty:
            stop(f"no rows mapped to county {county}")
        row = composition(county, frame)
        check = county_summary.loc[county_summary["county_for_national_map"].eq(county)]
        if check.empty:
            stop(f"county {county} missing from persisted county summary")
        persisted_total = int(check["total_assessed_records"].iloc[0])
        persisted_p1 = int(check["p1_count"].iloc[0])
        persisted_pre78 = float(check["share_pre_1978"].iloc[0]) * 100
        if persisted_total != row["assessed_records"] or persisted_p1 != row["p1_records"]:
            stop(
                f"county {county} mismatch vs persisted summary: "
                f"{row['assessed_records']}/{row['p1_records']} vs {persisted_total}/{persisted_p1}"
            )
        if abs(persisted_pre78 - row["pre_1978_share_all_percent"]) > 0.05:
            stop(f"county {county} pre-1978 share mismatch: {row['pre_1978_share_all_percent']} vs {persisted_pre78}")
        rows.append(row)

    result = pd.DataFrame(rows)
    result.to_csv(OUT_E, index=False)
    print(f"E saved: {OUT_E} (totals, P1 counts and pre-1978 shares matched persisted county summary)")
    return result


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union else np.nan


def section_f(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p1 = df["is_p1"].to_numpy()
    ber_top = (pd.to_numeric(df["r_ber"], errors="coerce") >= 0.80).to_numpy()
    co2_top = (pd.to_numeric(df["r_co2"], errors="coerce") >= 0.80).to_numpy()

    persisted = pd.read_csv(SENSITIVITY_FILE)
    persisted_ber_only = float(
        persisted.loc[persisted["check"].eq("ber_only_comparison"), "p1_jaccard_vs_baseline"].iloc[0]
    )
    j_p1_ber = jaccard(p1, ber_top)
    if abs(j_p1_ber - persisted_ber_only) > 1e-9:
        stop(f"combined-vs-BER Jaccard {j_p1_ber} != persisted {persisted_ber_only}")

    overlap_rows = pd.DataFrame(
        [
            {"comparison": "combined_P1_vs_ber_only_top20 (r_ber>=0.80)", "set_a_n": int(p1.sum()),
             "set_b_n": int(ber_top.sum()), "intersection_n": int((p1 & ber_top).sum()),
             "jaccard": j_p1_ber, "matches_persisted_0.8569": True},
            {"comparison": "combined_P1_vs_co2_only_top20 (r_co2>=0.80)", "set_a_n": int(p1.sum()),
             "set_b_n": int(co2_top.sum()), "intersection_n": int((p1 & co2_top).sum()),
             "jaccard": jaccard(p1, co2_top), "matches_persisted_0.8569": False},
            {"comparison": "ber_only_top20_vs_co2_only_top20", "set_a_n": int(ber_top.sum()),
             "set_b_n": int(co2_top.sum()), "intersection_n": int((ber_top & co2_top).sum()),
             "jaccard": jaccard(ber_top, co2_top), "matches_persisted_0.8569": False},
        ]
    )

    newly_captured_mask = p1 & ~ber_top
    n_new = int(newly_captured_mask.sum())
    print(f"F2 combined-P1 not in BER-only-top20: {n_new:,}")

    def profile(name: str, frame: pd.DataFrame) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        fuels = safe_text(frame["mainspaceheatingfuel"]).value_counts()
        for value, count in fuels.head(3).items():
            out.append({"cohort": name, "dimension": "mainspaceheatingfuel", "value": value,
                        "count": int(count), "percent_of_cohort": round(count / len(frame) * 100, 4)})
        periods = safe_text(frame["construction_period"]).value_counts()
        for value, count in periods.head(3).items():
            out.append({"cohort": name, "dimension": "construction_period", "value": value,
                        "count": int(count), "percent_of_cohort": round(count / len(frame) * 100, 4)})
        out.append({"cohort": name, "dimension": "median_berrating", "value": "",
                    "count": len(frame), "percent_of_cohort": float(frame["berrating"].median())})
        out.append({"cohort": name, "dimension": "median_co2rating", "value": "",
                    "count": len(frame), "percent_of_cohort": float(frame["co2rating"].median())})
        return out

    profile_rows = profile("combined_P1_not_in_ber_only_top20", df.loc[newly_captured_mask])
    profile_rows.extend(profile("all_P1", df.loc[df["is_p1"]]))
    profile_df = pd.DataFrame(profile_rows)

    overlap_rows.to_csv(OUT_F, index=False)
    profile_df.to_csv(OUT_F_PROFILE, index=False)
    print(f"F saved: {OUT_F} and {OUT_F_PROFILE}")
    return overlap_rows, profile_df


def section_g1(df: pd.DataFrame) -> pd.DataFrame:
    persisted = pd.read_csv(SENSITIVITY_FILE)
    baseline_p1 = set(df.loc[df["is_p1"], "row_id_original"].to_numpy())
    ids = df["row_id_original"].to_numpy()
    r_ber = pd.to_numeric(df["r_ber"], errors="coerce")
    r_co2 = pd.to_numeric(df["r_co2"], errors="coerce")

    rows: list[dict[str, Any]] = []
    for weight in WEIGHT_GRID:
        score = weight * r_ber + (1 - weight) * r_co2
        bands = pd.qcut(score, 5, labels=BAND_LABELS_ASCENDING)
        p1_w = set(ids[(bands == "P1").to_numpy()])
        enter = len(p1_w - baseline_p1)
        leave = len(baseline_p1 - p1_w)
        j = len(p1_w & baseline_p1) / len(p1_w | baseline_p1)
        check = persisted.loc[
            persisted["check"].eq("weight_perturbation")
            & persisted["comparison"].eq(f"w={weight:.1f}_vs_baseline_w=0.5")
        ]
        persisted_j = float(check["p1_jaccard_vs_baseline"].iloc[0])
        if abs(j - persisted_j) > 1e-9:
            stop(f"weight {weight}: Jaccard {j} != persisted {persisted_j}")
        rows.append(
            {
                "weight_ber": weight,
                "weight_co2": round(1 - weight, 1),
                "p1_n_under_weight": len(p1_w),
                "baseline_p1_n": len(baseline_p1),
                "records_entering_p1": enter,
                "records_leaving_p1": leave,
                "p1_jaccard_vs_baseline": j,
                "matches_persisted_csv": True,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(OUT_G1, index=False)
    print(f"G1 saved: {OUT_G1} (all Jaccards matched persisted sensitivity CSV)")
    return result


def section_g2(df: pd.DataFrame) -> None:
    ber = pd.to_numeric(df["berrating"], errors="coerce")
    co2 = pd.to_numeric(df["co2rating"], errors="coerce")
    r_ber_re = ber.rank(pct=True, method="average")
    r_co2_re = co2.rank(pct=True, method="average")
    max_diff_ber = float((r_ber_re - pd.to_numeric(df["r_ber"])).abs().max())
    max_diff_co2 = float((r_co2_re - pd.to_numeric(df["r_co2"])).abs().max())
    print(f"G2 rank-recompute max abs diff: r_ber {max_diff_ber:.2e}, r_co2 {max_diff_co2:.2e}")
    if max_diff_ber > 1e-12 or max_diff_co2 > 1e-12:
        stop("stored percentile ranks do not reproduce with rank(pct=True, method='average')")
    high_ber = pd.to_numeric(df["r_ber"]) >= 0.80
    high_co2 = pd.to_numeric(df["r_co2"]) >= 0.80
    print(f"G2 berrating q80 (full dataset) = {float(ber.quantile(0.80)):.4f}")
    print(f"G2 co2rating q80 (full dataset) = {float(co2.quantile(0.80)):.4f}")
    print(f"G2 min berrating inside r_ber>=0.80 set = {float(ber[high_ber].min()):.4f}")
    print(f"G2 max berrating outside set = {float(ber[~high_ber].max()):.4f}")
    print(f"G2 min co2rating inside r_co2>=0.80 set = {float(co2[high_co2].min()):.4f}")
    print(f"G2 max co2rating outside set = {float(co2[~high_co2].max()):.4f}")
    print(f"G2 n(r_ber>=0.80) = {int(high_ber.sum()):,}; n(r_co2>=0.80) = {int(high_co2.sum()):,}")


def section_e4() -> None:
    schema = pq.ParquetFile(CLEAN_FILE).schema_arrow
    matches = [name for name in schema.names if re.search(r"urban|rural|settlement|town", name, re.IGNORECASE)]
    print(f"E4 urban/rural-like columns in cleaned dataset: {matches if matches else 'NONE'}")


def main() -> None:
    check_outputs_absent()
    section_c2()
    df = load_scored()
    section_e(df)
    section_f(df)
    section_g1(df)
    section_g2(df)
    section_e4()
    print("CHECKS_27_DONE")


if __name__ == "__main__":
    main()
