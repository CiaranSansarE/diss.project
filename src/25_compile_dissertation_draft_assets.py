from pathlib import Path
import re
import shutil
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC_TABLES = ROOT / "Dissertation use stuff" / "04_key_tables"
SRC_FIGS = ROOT / "Dissertation use stuff" / "05_figures"
OUT = ROOT / "Dissertation Draft Tables and Charts"
FIG_DIR = OUT / "Figures"
TAB_DIR = OUT / "Tables"

for directory in (OUT, FIG_DIR, TAB_DIR):
    directory.mkdir(parents=True, exist_ok=True)

manifest = []
tables_for_workbook = {}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "savefig.dpi": 300,
    }
)

BLUE = "#2f5f9f"
TEAL = "#2a9d8f"
ROSE = "#c65d6e"
GOLD = "#d99a2b"
GRAY = "#59656f"
GREEN = "#4f8a5b"


def comma(value):
    try:
        if pd.isna(value):
            return ""
        return f"{int(round(float(value))):,}"
    except Exception:
        return str(value)


def pct(value, digits=1):
    try:
        if pd.isna(value):
            return ""
        numeric = float(value)
        if abs(numeric) <= 1:
            numeric *= 100
        return f"{numeric:.{digits}f}%"
    except Exception:
        return str(value)


def num(value, digits=3):
    try:
        if pd.isna(value):
            return ""
        return f"{float(value):,.{digits}f}"
    except Exception:
        return str(value)


def clean_sheet_name(name):
    name = re.sub(r"[^A-Za-z0-9_ ]+", "", name)
    name = re.sub(r"\s+", "_", name).strip("_")
    return name[:31] or "Sheet"


def wrap_label(label, width=22):
    return "\n".join(textwrap.wrap(str(label), width=width, break_long_words=False))


def write_table(df, filename, draft_location, source, why_include, notes=""):
    path = TAB_DIR / filename
    df.to_csv(path, index=False)

    sheet = clean_sheet_name(Path(filename).stem)
    base = sheet
    index = 2
    while sheet in tables_for_workbook:
        suffix = f"_{index}"
        sheet = base[: 31 - len(suffix)] + suffix
        index += 1
    tables_for_workbook[sheet] = df

    manifest.append(
        {
            "asset_path": str(path.relative_to(OUT)),
            "asset_type": "table_csv",
            "draft_location": draft_location,
            "source": source,
            "why_include": why_include,
            "notes": notes,
        }
    )
    return path


def save_figure(fig, stem, draft_location, source, why_include, notes=""):
    png = FIG_DIR / f"{stem}.png"
    svg = FIG_DIR / f"{stem}.svg"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for path, asset_type in ((png, "figure_png"), (svg, "figure_svg")):
        manifest.append(
            {
                "asset_path": str(path.relative_to(OUT)),
                "asset_type": asset_type,
                "draft_location": draft_location,
                "source": source,
                "why_include": why_include,
                "notes": notes,
            }
        )

    return png, svg


def label_targets(series):
    return series.map(TARGET_LABEL).fillna(series)


TARGET_LABEL = {
    "high_ber_top_10_percent": "High BER top 10%",
    "high_ber_top_20_percent": "High BER top 20%",
    "high_co2_top_10_percent": "High CO2 top 10%",
    "high_co2_top_20_percent": "High CO2 top 20%",
}

FEATURE_LABEL = {
    "construction_period": "Construction period",
    "mainwaterheatingfuel": "Main water-heating fuel",
    "groundfloorarea_sq_m": "Ground floor area",
    "dwellingtypedescr": "Dwelling type",
    "mainspaceheatingfuel": "Main space-heating fuel",
    "countyname": "County",
}


def load_tables():
    return {
        "clean_summary": pd.read_csv(SRC_TABLES / "clean_sample_summary_native_v1.csv"),
        "cleaning_log": pd.read_csv(SRC_TABLES / "cleaning_log_native_v1.csv"),
        "native_compare": pd.read_csv(SRC_TABLES / "native_vs_excel_raw_row_count_comparison_v1.csv"),
        "splits": pd.read_csv(SRC_TABLES / "model_a_split_counts_native_v1.csv"),
        "thresholds": pd.read_csv(SRC_TABLES / "model_a_train_thresholds_native_v1.csv"),
        "construction": pd.read_csv(SRC_TABLES / "eda_by_construction_period_native_v1.csv"),
        "heating": pd.read_csv(SRC_TABLES / "eda_by_mainspaceheatingfuel_native_v1.csv"),
        "dwelling": pd.read_csv(SRC_TABLES / "eda_by_dwelling_type_native_v1.csv"),
        "disagree": pd.read_csv(SRC_TABLES / "ber_co2_disagreement_cells_native_v1.csv"),
        "metrics": pd.read_csv(SRC_TABLES / "model_a_classification_metrics_native_v1.csv"),
        "shap_cmp": pd.read_csv(SRC_TABLES / "model_a_shap_ber_vs_co2_comparison_native_v1.csv"),
        "priority_counts": pd.read_csv(SRC_TABLES / "priority_score_band_counts_native_v1.csv"),
        "priority_profiles": pd.read_csv(SRC_TABLES / "priority_score_band_profiles_native_v1.csv"),
        "priority_sens": pd.read_csv(SRC_TABLES / "priority_score_sensitivity_native_v1.csv"),
        "counties": pd.read_csv(SRC_TABLES / "top_counties_by_p1_share_native_v1.csv"),
        "recovered_years": pd.read_csv(SRC_TABLES / "recovered_rows_year_distribution_native_v1.csv"),
        "holdout_metrics": pd.read_csv(SRC_TABLES / "holdout_2026_prevalence_aware_metrics_native_v1.csv"),
        "regimes": pd.read_csv(SRC_TABLES / "ber_co2_threshold_regimes_native_v1.csv"),
    }


def make_tables(tables):
    clean_summary_map = dict(zip(tables["clean_summary"]["metric"], tables["clean_summary"]["value"]))
    native_compare = tables["native_compare"]
    cleaning_log = tables["cleaning_log"]
    splits = tables["splits"]
    thresholds = tables["thresholds"]
    construction = tables["construction"]
    heating = tables["heating"]
    dwelling = tables["dwelling"]
    disagree = tables["disagree"]
    metrics = tables["metrics"]
    shap_cmp = tables["shap_cmp"]
    priority_counts = tables["priority_counts"]
    priority_profiles = tables["priority_profiles"]
    priority_sens = tables["priority_sens"]
    counties = tables["counties"]
    recovered_years = tables["recovered_years"]
    holdout_metrics = tables["holdout_metrics"]

    nc = native_compare.iloc[0]
    source_rebuild = pd.DataFrame(
        [
            {
                "Metric": "Excel workbook rows",
                "Value": comma(nc["excel_xlsx_rows"]),
                "Interpretation": "The initial spreadsheet extract matched the Excel row-limit warning sign.",
            },
            {
                "Metric": "Native text-source rows",
                "Value": comma(nc["native_text_rows"]),
                "Interpretation": "Final analysis source of truth.",
            },
            {
                "Metric": "Additional rows recovered from native source",
                "Value": comma(nc["additional_rows_in_native"]),
                "Interpretation": f"{num(nc['percent_more_rows_than_excel'], 1)}% more rows than the Excel-limited source.",
            },
            {
                "Metric": "Final cleaned existing-dwelling records",
                "Value": comma(clean_summary_map["final_cleaned_rows"]),
                "Interpretation": "Main analytical base after documented cleaning.",
            },
            {
                "Metric": "Percent of native raw records retained",
                "Value": pct(clean_summary_map["percent_retained"], 1),
                "Interpretation": "Retained after filtering to valid existing-dwelling BER/CO2 records.",
            },
            {
                "Metric": "Final cleaned columns",
                "Value": comma(clean_summary_map["column_count"]),
                "Interpretation": "Available columns in the cleaned native dataset.",
            },
            {
                "Metric": "Assessment-year range",
                "Value": f"{int(clean_summary_map['min_assessment_year'])}-{int(clean_summary_map['max_assessment_year'])}",
                "Interpretation": "Main time span in final cleaned data.",
            },
            {
                "Metric": "2026 post-scale-change records",
                "Value": f"{comma(clean_summary_map['flag_after_ber_scale_change_count'])} ({pct(clean_summary_map['flag_after_ber_scale_change_percent'], 3)})",
                "Interpretation": "Quarantined as sensitivity evidence.",
            },
        ]
    )
    write_table(
        source_rebuild,
        "Table_3_0_native_source_rebuild_summary.csv",
        "Chapter 3 / optional early methods table",
        "native_vs_excel_raw_row_count_comparison_v1.csv; clean_sample_summary_native_v1.csv",
        "Shows why the native rebuild is essential and gives the final analytical base.",
    )

    cleaning_tbl = cleaning_log.rename(
        columns={
            "step_number": "Step",
            "rule": "Cleaning rule",
            "rows_before": "Rows before",
            "rows_removed": "Rows removed",
            "rows_after": "Rows after",
            "percent_removed_from_previous": "Percent removed from previous step",
            "rationale": "Rationale",
        }
    )[
        [
            "Step",
            "Cleaning rule",
            "Rows before",
            "Rows removed",
            "Rows after",
            "Percent removed from previous step",
            "Rationale",
        ]
    ]
    for column in ["Rows before", "Rows removed", "Rows after"]:
        cleaning_tbl[column] = cleaning_tbl[column].map(comma)
    cleaning_tbl["Percent removed from previous step"] = cleaning_tbl[
        "Percent removed from previous step"
    ].map(lambda value: pct(value, 3))
    write_table(
        cleaning_tbl,
        "Table_3_1_cleaning_pipeline_native_source.csv",
        "Table 3.1",
        "cleaning_log_native_v1.csv",
        "Documents the sequential cleaning pipeline in the draft.",
    )

    role_map = {
        "train": "Model fitting and training-derived thresholds",
        "validation": "Model selection and tuning check",
        "test": "Main 2025 generalisation test",
        "sensitivity_holdout": "2026 sensitivity holdout after BER scale/method change",
    }
    split_tbl = splits.copy()
    split_tbl["Role"] = split_tbl["split"].map(role_map)
    split_tbl["Assessment years"] = split_tbl.apply(
        lambda row: f"{int(row['assessment_year_min'])}"
        if int(row["assessment_year_min"]) == int(row["assessment_year_max"])
        else f"{int(row['assessment_year_min'])}-{int(row['assessment_year_max'])}",
        axis=1,
    )
    split_tbl = split_tbl[
        [
            "split",
            "Role",
            "row_count",
            "percent_of_modelling_view",
            "Assessment years",
            "post_scale_change_count",
            "post_scale_change_percent",
        ]
    ].rename(
        columns={
            "split": "Split",
            "row_count": "Records",
            "percent_of_modelling_view": "Percent of modelling view",
            "post_scale_change_count": "Post-scale-change records",
            "post_scale_change_percent": "Post-scale-change percent",
        }
    )
    split_tbl["Records"] = split_tbl["Records"].map(comma)
    split_tbl["Percent of modelling view"] = split_tbl["Percent of modelling view"].map(
        lambda value: pct(value, 2)
    )
    split_tbl["Post-scale-change records"] = split_tbl["Post-scale-change records"].map(comma)
    split_tbl["Post-scale-change percent"] = split_tbl["Post-scale-change percent"].map(
        lambda value: pct(value, 2)
    )
    write_table(
        split_tbl,
        "Table_3_2_model_a_temporal_split.csv",
        "Chapter 3 methods",
        "model_a_split_counts_native_v1.csv",
        "Gives the train/validation/test/holdout design used throughout Model A.",
    )

    thr_tbl = thresholds.copy()
    thr_tbl["Target"] = thr_tbl["target_name"].map(TARGET_LABEL)
    thr_tbl["Training quantile"] = thr_tbl["training_quantile"].map(lambda value: f"{float(value):.1f}")
    thr_tbl["Threshold value"] = thr_tbl["threshold_value"].map(lambda value: num(value, 2))
    thr_tbl["Training positives"] = thr_tbl["train_positive_count"].map(comma)
    thr_tbl["Training positive rate"] = thr_tbl["train_positive_rate"].map(lambda value: pct(value, 2))
    thr_tbl = thr_tbl[
        [
            "Target",
            "continuous_source_target",
            "Training quantile",
            "Threshold value",
            "Training positives",
            "Training positive rate",
            "threshold_rule",
        ]
    ].rename(
        columns={
            "continuous_source_target": "Continuous source variable",
            "threshold_rule": "Threshold rule",
        }
    )
    write_table(
        thr_tbl,
        "Table_3_3_model_a_training_thresholds.csv",
        "Chapter 3 methods / target construction",
        "model_a_train_thresholds_native_v1.csv",
        "Keeps threshold definitions explicit and prevents mixing train-period thresholds with full-dataset priority-score ranks.",
    )

    pre1900 = construction.loc[construction["construction_period"].eq("pre_1900")].iloc[0]
    newest = construction.loc[construction["construction_period"].eq("2021_plus")].iloc[0]
    solid = heating.loc[heating["mainspaceheatingfuel"].eq("Solid Multi-Fuel")].iloc[0]
    oil = heating.loc[heating["mainspaceheatingfuel"].eq("Heating Oil")].iloc[0]
    sod = heating.loc[heating["mainspaceheatingfuel"].eq("Sod Peat")].iloc[0]
    detached = dwelling.loc[dwelling["dwellingtypedescr"].eq("Detached house")].iloc[0]
    apartment = dwelling.loc[dwelling["dwellingtypedescr"].eq("Mid-floor apartment")].iloc[0]
    feature_summary = pd.DataFrame(
        [
            {
                "Feature group": "Construction period",
                "Pattern observed": "Older construction periods have higher mean BER and CO2.",
                "Key evidence": f"pre-1900 mean BER {num(pre1900['mean_berrating'], 1)} and CO2 {num(pre1900['mean_co2rating'], 1)} versus 2021+ mean BER {num(newest['mean_berrating'], 1)} and CO2 {num(newest['mean_co2rating'], 1)}.",
                "Interpretation": "Supports construction period as a low-information screening signal.",
                "Caution": "Descriptive association, not a causal age effect.",
            },
            {
                "Feature group": "Main space-heating fuel",
                "Pattern observed": "Solid, peat and oil categories have elevated modelled CO2.",
                "Key evidence": f"Sod Peat mean CO2 {num(sod['mean_co2rating'], 1)}, Solid Multi-Fuel {num(solid['mean_co2rating'], 1)}, Heating Oil {num(oil['mean_co2rating'], 1)}.",
                "Interpretation": "Shows why CO2 adds information beyond BER-only ranking.",
                "Caution": "Fuel is correlated with age, geography, dwelling type and floor area.",
            },
            {
                "Feature group": "Dwelling type",
                "Pattern observed": "Mean BER/CO2 differs by dwelling form.",
                "Key evidence": f"Detached houses are {pct(detached['percent_of_dataset'], 1)} of records with mean CO2 {num(detached['mean_co2rating'], 1)}; mid-floor apartments have mean CO2 {num(apartment['mean_co2rating'], 1)}.",
                "Interpretation": "Dwelling form helps describe stock composition and screening risk.",
                "Caution": "Some generic dwelling categories are small or mixed.",
            },
            {
                "Feature group": "Floor area",
                "Pattern observed": "Floor area is retained as an interpretable low-information numeric predictor.",
                "Key evidence": f"Cleaned dataset median floor area {num(clean_summary_map['median_groundfloorarea_sq_m'], 1)} m2; mean {num(clean_summary_map['mean_groundfloorarea_sq_m'], 1)} m2.",
                "Interpretation": "Useful broad size signal for Model A and SHAP interpretation.",
                "Caution": "Does not capture fabric quality or occupancy behaviour.",
            },
            {
                "Feature group": "County",
                "Pattern observed": "County patterns provide descriptive geographic context.",
                "Key evidence": "County tables summarise P1 share, mean priority score and fuel mix.",
                "Interpretation": "Useful for communicating where assessed high-priority records appear.",
                "Caution": "Not a final geographic allocation measure; assessment coverage and stock mix matter.",
            },
        ]
    )
    write_table(
        feature_summary,
        "Table_4_1_key_low_information_feature_summary.csv",
        "Table 4.1",
        "eda_by_construction_period_native_v1.csv; eda_by_mainspaceheatingfuel_native_v1.csv; eda_by_dwelling_type_native_v1.csv; clean_sample_summary_native_v1.csv",
        "Provides a compact EDA bridge from descriptive patterns to Model A features.",
    )

    order = ["high_both", "high_ber_not_high_co2", "high_co2_not_high_ber", "low_both_or_middle"]
    labels = {
        "high_both": "High on both BER and CO2",
        "high_ber_not_high_co2": "High BER only",
        "high_co2_not_high_ber": "High CO2 only",
        "low_both_or_middle": "High on neither / middle",
    }
    dis_tbl = disagree.set_index("disagreement_category").loc[order].reset_index()
    dis_tbl["Category"] = dis_tbl["disagreement_category"].map(labels)
    dis_tbl = dis_tbl[
        [
            "Category",
            "count",
            "percent_of_dataset",
            "mean_berrating",
            "mean_co2rating",
            "mean_groundfloorarea_sq_m",
            "definition",
        ]
    ].rename(
        columns={
            "count": "Records",
            "percent_of_dataset": "Percent of dataset",
            "mean_berrating": "Mean BER rating",
            "mean_co2rating": "Mean CO2 rating",
            "mean_groundfloorarea_sq_m": "Mean floor area m2",
            "definition": "High-risk definition",
        }
    )
    dis_tbl["Records"] = dis_tbl["Records"].map(comma)
    dis_tbl["Percent of dataset"] = dis_tbl["Percent of dataset"].map(lambda value: pct(value, 2))
    for column in ["Mean BER rating", "Mean CO2 rating", "Mean floor area m2"]:
        dis_tbl[column] = dis_tbl[column].map(lambda value: num(value, 1))
    write_table(
        dis_tbl,
        "Table_4_2_and_6_4_BER_CO2_high_risk_overlap_disagreement.csv",
        "Table 4.2 and Table 6.4",
        "ber_co2_disagreement_cells_native_v1.csv",
        "Shows the overlap and off-diagonal groups that motivate the combined BER/CO2 score.",
    )

    hgb_test = metrics[
        metrics["split"].eq("test") & metrics["model_name"].eq("HistGradientBoostingClassifier")
    ].copy()
    hgb_test["Target"] = hgb_test["target_name"].map(TARGET_LABEL)
    perf = hgb_test[
        [
            "Target",
            "realised_positive_rate",
            "precision_at_top_10_percent",
            "recall_at_top_10_percent",
            "precision_at_top_20_percent",
            "recall_at_top_20_percent",
            "average_precision",
            "roc_auc",
        ]
    ].rename(
        columns={
            "realised_positive_rate": "Realised prevalence",
            "precision_at_top_10_percent": "Precision@10%",
            "recall_at_top_10_percent": "Recall@10%",
            "precision_at_top_20_percent": "Precision@20%",
            "recall_at_top_20_percent": "Recall@20%",
            "average_precision": "PR-AUC",
            "roc_auc": "ROC-AUC",
        }
    )
    for column in perf.columns:
        if column != "Target":
            perf[column] = perf[column].map(lambda value: num(value, 4))
    write_table(
        perf,
        "Table_5_1_HGB_2025_test_screening_performance.csv",
        "Table 5.1",
        "model_a_classification_metrics_native_v1.csv",
        "Headline Model A test-set performance table requested by the draft.",
    )

    shap_tbl = shap_cmp.rename(
        columns={
            "feature_name": "Feature",
            "ber_top20_mean_abs_shap": "BER top-20 mean |SHAP|",
            "ber_rank": "BER rank",
            "co2_top20_mean_abs_shap": "CO2 top-20 mean |SHAP|",
            "co2_rank": "CO2 rank",
            "interpretation_note": "Interpretation note",
        }
    )
    shap_tbl["Feature"] = shap_tbl["Feature"].map(FEATURE_LABEL).fillna(shap_tbl["Feature"])
    for column in ["BER top-20 mean |SHAP|", "CO2 top-20 mean |SHAP|"]:
        shap_tbl[column] = shap_tbl[column].map(lambda value: num(value, 4))
    write_table(
        shap_tbl,
        "Table_5_2_SHAP_feature_importance_comparison.csv",
        "Table 5.2",
        "model_a_shap_ber_vs_co2_comparison_native_v1.csv",
        "Compares which low-information features drive high BER versus high CO2 screening.",
    )

    robust_tbl = pd.DataFrame(
        [
            {
                "Check": "Native-source rebuild",
                "Purpose": "Tests whether final evidence uses the complete native source rather than the Excel-limited pilot.",
                "Headline result": "Native source has 1,411,418 rows, recovering 362,843 rows; all final outputs use native_v1.",
                "Interpretation": "Source validation strengthens the methodology.",
            },
            {
                "Check": "Temporal split",
                "Purpose": "Tests generalisation to later assessment years.",
                "Headline result": "Train <=2023; validation 2024; main test 2025; 2026 held out for sensitivity.",
                "Interpretation": "Avoids random-split optimism and supports screening framing.",
            },
            {
                "Check": "Feature-twin sensitivity",
                "Purpose": "Checks whether repeated coarse feature signatures drive test performance.",
                "Headline result": "No-twin recall@20 difference: BER top-20 +0.0088; CO2 top-20 -0.0093.",
                "Interpretation": "Performance does not collapse when feature twins are removed, but limitation should be disclosed.",
            },
            {
                "Check": "Outlier-cap sensitivity",
                "Purpose": "Checks whether BER/CO2 cap choices drive results.",
                "Headline result": "Top-20 recall@20 varied by at most about 0.013; rank Spearman >=0.9967.",
                "Interpretation": "Screening conclusions are robust to plausible cap choices.",
            },
            {
                "Check": "2026 scale-change sensitivity",
                "Purpose": "Checks behaviour after the 24 May 2026 BER scale/method change.",
                "Headline result": "BER top-20 stable; CO2 top-10 post-change performance weaker and treated cautiously.",
                "Interpretation": "Main conclusions should rely on 2025 test results, with 2026 as sensitivity only.",
            },
            {
                "Check": "LogisticRegression encoding audit",
                "Purpose": "Confirms fairness of the linear benchmark.",
                "Headline result": "LogisticRegression uses one-hot categorical encoding; HGB uses ordinal encoding suited to trees.",
                "Interpretation": "HGB advantage is meaningful relative to a fair linear benchmark.",
            },
        ]
    )
    write_table(
        robust_tbl,
        "Table_5_3_Model_A_robustness_and_sensitivity_checks.csv",
        "Table 5.3",
        "results_summary_native_v1.md; feature_twin_recheck_metrics_native_v1.csv; outlier_sensitivity_rank_stability_native_v1.csv; lr_encoding_audit_native_v1.csv",
        "Compact robustness table for the Model A chapter.",
    )

    score_components = pd.DataFrame(
        [
            {
                "Component": "BER percentile rank (r_ber)",
                "Definition": "Full-dataset percentile rank of cleaned BER rating; higher values indicate higher modelled primary energy demand.",
                "Role in score": "Captures modelled energy-demand priority.",
            },
            {
                "Component": "CO2 percentile rank (r_co2)",
                "Definition": "Full-dataset percentile rank of cleaned CO2 rating; higher values indicate higher modelled emissions.",
                "Role in score": "Captures modelled emissions priority.",
            },
            {
                "Component": "Equal weighting",
                "Definition": "priority_score = 0.5 * r_ber + 0.5 * r_co2.",
                "Role in score": "Keeps the score transparent without introducing unsupported policy weights.",
            },
            {
                "Component": "Priority bands",
                "Definition": "P1 to P5 quintiles of the priority score, with P1 as the highest-priority top 20%.",
                "Role in score": "Turns a continuous rank into interpretable technical priority groups.",
            },
        ]
    )
    write_table(
        score_components,
        "Table_6_1_priority_score_components.csv",
        "Table 6.1",
        "priority_score_native_v1_notes.md; priority_score_band_edges_native_v1.csv",
        "Explains the priority-score formula and banding in a compact method table.",
    )

    selected_profile_keys = [
        ("construction_period", "pre_1900", "Construction period: pre-1900", "Very old stock is strongly over-represented in P1."),
        ("construction_period", "1900_1944", "Construction period: 1900-1944", "Early twentieth-century stock is strongly over-represented in P1."),
        ("construction_period", "1945_1978", "Construction period: 1945-1978", "Mid-century stock makes up the largest construction-period block in P1."),
        ("mainspaceheatingfuel", "Heating Oil", "Main space heating: Heating Oil", "Oil is a large component of the P1 group."),
        ("mainspaceheatingfuel", "Solid Multi-Fuel", "Main space heating: Solid Multi-Fuel", "Solid-fuel records are heavily over-represented in P1."),
        ("mainspaceheatingfuel", "Manufactured Smokeless Fuel", "Main space heating: Manufactured Smokeless Fuel", "High-emissions fuel category is heavily over-represented."),
        ("mainspaceheatingfuel", "Electricity", "Main space heating: Electricity", "Electric heating appears in P1 but interpretation differs from solid/oil cases."),
    ]
    profile_rows = []
    for dimension, value, label, interpretation in selected_profile_keys:
        match = priority_profiles[
            priority_profiles["priority_band"].eq("P1")
            & priority_profiles["dimension"].eq(dimension)
            & priority_profiles["value"].eq(value)
        ]
        if match.empty:
            continue
        row = match.iloc[0]
        profile_rows.append(
            {
                "Characteristic": label,
                "P1 profile": pct(row["percent_of_band"], 1),
                "Full cleaned dataset profile": pct(row["percent_of_population"], 1),
                "Over-representation ratio": num(row["over_representation_ratio"], 2),
                "Interpretation": interpretation,
            }
        )
    p1 = priority_counts.loc[priority_counts["priority_band"].eq("P1")].iloc[0]
    profile_rows.insert(
        0,
        {
            "Characteristic": "P1 band headline",
            "P1 profile": f"{comma(p1['count'])} records; mean BER {num(p1['mean_berrating'], 1)}; mean CO2 {num(p1['mean_co2rating'], 1)}",
            "Full cleaned dataset profile": f"{comma(clean_summary_map['final_cleaned_rows'])} records; mean BER {num(clean_summary_map['mean_berrating'], 1)}; mean CO2 {num(clean_summary_map['mean_co2rating'], 1)}",
            "Over-representation ratio": "",
            "Interpretation": "P1 has substantially higher modelled BER and CO2 than the full cleaned dataset.",
        },
    )
    write_table(
        pd.DataFrame(profile_rows),
        "Table_6_2_P1_highest_technical_priority_profile.csv",
        "Table 6.2",
        "priority_score_band_counts_native_v1.csv; priority_score_band_profiles_native_v1.csv",
        "Profiles the P1 group in the terms used by the draft.",
    )

    band_tbl = priority_counts[
        [
            "priority_band",
            "count",
            "percent_of_dataset",
            "score_min",
            "score_max",
            "mean_berrating",
            "median_berrating",
            "mean_co2rating",
            "median_co2rating",
        ]
    ].rename(
        columns={
            "priority_band": "Priority band",
            "count": "Records",
            "percent_of_dataset": "Percent of dataset",
            "score_min": "Score minimum",
            "score_max": "Score maximum",
            "mean_berrating": "Mean BER",
            "median_berrating": "Median BER",
            "mean_co2rating": "Mean CO2",
            "median_co2rating": "Median CO2",
        }
    )
    band_tbl["Records"] = band_tbl["Records"].map(comma)
    band_tbl["Percent of dataset"] = band_tbl["Percent of dataset"].map(lambda value: pct(value, 2))
    for column in ["Score minimum", "Score maximum"]:
        band_tbl[column] = band_tbl[column].map(lambda value: num(value, 4))
    for column in ["Mean BER", "Median BER", "Mean CO2", "Median CO2"]:
        band_tbl[column] = band_tbl[column].map(lambda value: num(value, 1))
    write_table(
        band_tbl,
        "Table_A4_priority_band_gradient_supporting.csv",
        "Appendix or Chapter 6 support",
        "priority_score_band_counts_native_v1.csv",
        "Shows the monotonic BER/CO2 gradient across P1-P5 priority bands.",
    )

    priority = pd.read_parquet(
        ROOT / "data" / "processed" / "ber_priority_score_native_v1.parquet",
        columns=["r_ber", "r_co2", "priority_band", "priority_score", "berrating", "co2rating"],
    )
    combined_p1 = priority["priority_band"].eq("P1")
    ber_only = priority["r_ber"].ge(0.8)
    shared = int((combined_p1 & ber_only).sum())
    enter = int((combined_p1 & ~ber_only).sum())
    leave = int((~combined_p1 & ber_only).sum())
    union = int((combined_p1 | ber_only).sum())
    movement_tbl = pd.DataFrame(
        [
            {
                "Measure": "Combined BER/CO2 P1 records",
                "Value": comma(combined_p1.sum()),
                "Interpretation": "Highest-priority top 20% under equal-weighted BER/CO2 score.",
            },
            {
                "Measure": "BER-only top-20% records",
                "Value": comma(ber_only.sum()),
                "Interpretation": "Top 20% by BER percentile rank alone.",
            },
            {
                "Measure": "Shared by both approaches",
                "Value": comma(shared),
                "Interpretation": "Records selected by both combined and BER-only ranking.",
            },
            {
                "Measure": "Enter P1 when CO2 is included",
                "Value": comma(enter),
                "Interpretation": "Records included by combined score but missed by BER-only ranking.",
            },
            {
                "Measure": "Leave P1 when CO2 is included",
                "Value": comma(leave),
                "Interpretation": "Records selected by BER-only ranking but not by combined score.",
            },
            {
                "Measure": "P1 Jaccard overlap",
                "Value": num(shared / union, 4),
                "Interpretation": "Overlap between combined P1 and BER-only top-20% sets.",
            },
        ]
    )
    write_table(
        movement_tbl,
        "Table_6_3_BER_only_vs_combined_P1_movement.csv",
        "Table 6.3",
        "ber_priority_score_native_v1.parquet; priority_score_sensitivity_native_v1.csv",
        "Quantifies how adding CO2 changes the highest-priority group.",
    )

    def sens_label(row):
        comparison = row["comparison"]
        if row["check"] == "weight_perturbation":
            return comparison.replace("_vs_baseline_w=0.5", "").replace("w=", "Weight w=")
        if row["check"] == "score_basis":
            return "Min-max raw-value score vs percentile-rank score"
        if row["check"] == "outlier_cap_interaction":
            return comparison.replace("_vs_", " vs ").replace("_", " ")
        if row["check"] == "ber_only_comparison":
            return "Combined P1 vs BER-only top 20%"
        return comparison

    sens_tbl = priority_sens.copy()
    sens_tbl["Sensitivity check"] = sens_tbl.apply(sens_label, axis=1)
    sens_tbl = sens_tbl[
        ["check", "Sensitivity check", "n_rows", "spearman_vs_baseline", "p1_jaccard_vs_baseline", "detail"]
    ].rename(
        columns={
            "check": "Check family",
            "n_rows": "Rows compared",
            "spearman_vs_baseline": "Spearman vs baseline",
            "p1_jaccard_vs_baseline": "P1 Jaccard vs baseline",
            "detail": "Detail",
        }
    )
    sens_tbl["Rows compared"] = sens_tbl["Rows compared"].astype(str)
    sens_tbl["Spearman vs baseline"] = sens_tbl["Spearman vs baseline"].map(
        lambda value: "" if pd.isna(value) else num(value, 4)
    )
    sens_tbl["P1 Jaccard vs baseline"] = sens_tbl["P1 Jaccard vs baseline"].map(
        lambda value: "" if pd.isna(value) else num(value, 4)
    )
    write_table(
        sens_tbl,
        "Table_6_5_priority_score_sensitivity_checks.csv",
        "Table 6.5",
        "priority_score_sensitivity_native_v1.csv",
        "Summarises robustness of the combined score to weights, basis, caps and BER-only comparison.",
    )

    county_tbl = counties.head(15).copy()
    county_tbl = county_tbl[
        [
            "county_for_national_map",
            "total_assessed_records",
            "p1_count",
            "p1_share",
            "mean_priority_score",
            "mean_berrating",
            "mean_co2rating",
            "share_heating_oil",
            "share_solid_fuel",
            "share_electricity",
            "share_mains_gas",
        ]
    ].rename(
        columns={
            "county_for_national_map": "County",
            "total_assessed_records": "Assessed records",
            "p1_count": "P1 records",
            "p1_share": "P1 share",
            "mean_priority_score": "Mean priority score",
            "mean_berrating": "Mean BER",
            "mean_co2rating": "Mean CO2",
            "share_heating_oil": "Heating-oil share",
            "share_solid_fuel": "Solid-fuel share",
            "share_electricity": "Electricity share",
            "share_mains_gas": "Mains-gas share",
        }
    )
    for column in ["Assessed records", "P1 records"]:
        county_tbl[column] = county_tbl[column].map(comma)
    for column in ["P1 share", "Heating-oil share", "Solid-fuel share", "Electricity share", "Mains-gas share"]:
        county_tbl[column] = county_tbl[column].map(lambda value: pct(value, 1))
    for column in ["Mean priority score", "Mean BER", "Mean CO2"]:
        county_tbl[column] = county_tbl[column].map(lambda value: num(value, 3 if column == "Mean priority score" else 1))
    write_table(
        county_tbl,
        "Table_6_6_top_counties_by_P1_share.csv",
        "Table 6.6 alternative to Figure 6.1",
        "top_counties_by_p1_share_native_v1.csv",
        "Gives the county-level descriptive summary if a map is not used.",
    )

    rec_tbl = recovered_years.rename(
        columns={
            "assessment_year": "Assessment year",
            "native_canonical_rows": "Native rows",
            "xlsx_canonical_rows": "Excel rows",
            "native_minus_xlsx": "Recovered rows",
            "percent_of_total_recovered_rows": "Percent of all recovered rows",
            "percent_of_native_year_recovered": "Percent of native year recovered",
        }
    )
    for column in ["Native rows", "Excel rows", "Recovered rows"]:
        rec_tbl[column] = rec_tbl[column].map(comma)
    for column in ["Percent of all recovered rows", "Percent of native year recovered"]:
        rec_tbl[column] = rec_tbl[column].map(lambda value: pct(value, 2))
    write_table(
        rec_tbl,
        "Table_A1_recovered_rows_by_assessment_year.csv",
        "Appendix / data validation support",
        "recovered_rows_year_distribution_native_v1.csv",
        "Documents that recovered rows were concentrated in recent years relevant to the temporal split.",
    )

    hold_tbl = holdout_metrics.copy()
    hold_tbl = hold_tbl[
        [
            "target_name",
            "cohort",
            "n_rows",
            "realised_positive_rate",
            "average_precision",
            "pr_auc_over_prevalence",
            "roc_auc",
            "precision_at_top_20_percent",
            "recall_at_top_20_percent",
        ]
    ].rename(
        columns={
            "target_name": "Target",
            "cohort": "2026 cohort",
            "n_rows": "Rows",
            "realised_positive_rate": "Prevalence",
            "average_precision": "PR-AUC",
            "pr_auc_over_prevalence": "PR-AUC / prevalence",
            "roc_auc": "ROC-AUC",
            "precision_at_top_20_percent": "Precision@20%",
            "recall_at_top_20_percent": "Recall@20%",
        }
    )
    hold_tbl["Target"] = label_targets(hold_tbl["Target"])
    hold_tbl["Rows"] = hold_tbl["Rows"].map(comma)
    for column in ["Prevalence", "PR-AUC", "PR-AUC / prevalence", "ROC-AUC", "Precision@20%", "Recall@20%"]:
        hold_tbl[column] = hold_tbl[column].map(lambda value: num(value, 4) if pd.notna(value) else "")
    write_table(
        hold_tbl,
        "Table_A2_2026_scale_change_pre_post_metrics.csv",
        "Appendix / sensitivity support",
        "holdout_2026_prevalence_aware_metrics_native_v1.csv",
        "Supports the cautious handling of 2026 post-scale-change records.",
    )

    return hgb_test, shap_cmp


def full_dataset_threshold(regimes, measure):
    match = regimes[
        regimes["regime"].eq("descriptive_full_dataset")
        & regimes["measure"].eq(measure)
        & regimes["quantile"].eq(0.8)
    ]
    if match.empty:
        return 299.40 if measure == "berrating" else 69.47
    return float(match["threshold_value"].iloc[0])


def make_figures(tables, hgb_test, shap_cmp):
    construction = tables["construction"]
    heating = tables["heating"]
    counties = tables["counties"]
    recovered_years = tables["recovered_years"]
    regimes = tables["regimes"]
    priority_counts = tables["priority_counts"]

    ratings = pd.read_parquet(
        ROOT / "data" / "processed" / "ber_priority_score_native_v1.parquet",
        columns=["berrating", "co2rating", "r_ber", "r_co2", "priority_band"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(ratings["berrating"], bins=np.linspace(0, 1500, 90), color=BLUE, alpha=0.86)
    axes[0].axvline(ratings["berrating"].mean(), color=ROSE, lw=1.8, label=f"Mean {ratings['berrating'].mean():.1f}")
    axes[0].axvline(ratings["berrating"].median(), color=GOLD, lw=1.8, label=f"Median {ratings['berrating'].median():.1f}")
    axes[0].set_title("BER rating distribution")
    axes[0].set_xlabel("BER rating (kWh/m2/year)")
    axes[0].set_ylabel("Record count")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False)
    axes[1].hist(ratings["co2rating"], bins=np.linspace(0, 500, 90), color=TEAL, alpha=0.86)
    axes[1].axvline(ratings["co2rating"].mean(), color=ROSE, lw=1.8, label=f"Mean {ratings['co2rating'].mean():.1f}")
    axes[1].axvline(ratings["co2rating"].median(), color=GOLD, lw=1.8, label=f"Median {ratings['co2rating'].median():.1f}")
    axes[1].set_title("CO2 rating distribution")
    axes[1].set_xlabel("CO2 rating (kgCO2/m2/year)")
    axes[1].set_ylabel("Record count")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False)
    fig.suptitle("Figure 4.1: Distribution of modelled BER and CO2 outcomes")
    fig.text(0.01, -0.03, "Note: y-axis uses a log scale to show the right tail of the cleaned native dataset.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_4_1_BER_CO2_distribution_histograms",
        "Figure 4.1",
        "ber_priority_score_native_v1.parquet",
        "Shows right-skewed BER and CO2 distributions, motivating screening/ranking rather than exact prediction alone.",
    )

    construct_order = ["pre_1900", "1900_1944", "1945_1978", "1979_1993", "1994_2005", "2006_2011", "2012_2020", "2021_plus"]
    con = construction.set_index("construction_period").loc[construct_order].reset_index()
    labels = [value.replace("_", "-") if value != "2021_plus" else "2021+" for value in con["construction_period"]]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True)
    axes[0].bar(labels, con["mean_berrating"], color=BLUE)
    axes[0].set_ylabel("Mean BER rating")
    axes[0].set_title("Mean BER by construction period")
    axes[1].bar(labels, con["mean_co2rating"], color=TEAL)
    axes[1].set_ylabel("Mean CO2 rating")
    axes[1].set_title("Mean CO2 by construction period")
    axes[1].set_xlabel("Construction period")
    for ax in axes:
        ax.tick_params(axis="x", rotation=35)
    fig.suptitle("Figure 4.2: Mean BER and CO2 ratings by construction period")
    fig.text(0.01, -0.02, "Note: descriptive BER/DEAP modelled outputs; not causal estimates of dwelling age effects.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_4_2_mean_BER_CO2_by_construction_period",
        "Figure 4.2",
        "eda_by_construction_period_native_v1.csv",
        "Shows the construction-period gradient that links EDA to Model A and SHAP.",
    )

    hfuel = heating[heating["count"] >= 1000].sort_values("mean_co2rating", ascending=False).head(10)
    hfuel = hfuel.sort_values("mean_co2rating")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([wrap_label(value, 28) for value in hfuel["mainspaceheatingfuel"]], hfuel["mean_co2rating"], color=ROSE)
    ax.set_xlabel("Mean CO2 rating (kgCO2/m2/year)")
    ax.set_title("Figure 4.3: Highest mean CO2 ratings by main space-heating fuel")
    for index, (_, row) in enumerate(hfuel.iterrows()):
        ax.text(row["mean_co2rating"] + 2, index, f"{row['mean_co2rating']:.1f}  (n={int(row['count']):,})", va="center", fontsize=8)
    ax.set_xlim(0, max(hfuel["mean_co2rating"]) * 1.28)
    fig.text(0.01, -0.02, "Note: categories shown only where count >= 1,000; descriptive associations, not fuel-switching effects.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_4_3_mean_CO2_by_main_space_heating_fuel",
        "Figure 4.3",
        "eda_by_mainspaceheatingfuel_native_v1.csv",
        "Shows why fuel type is central to modelled CO2 and why CO2 should complement BER.",
    )

    full_ber_q80 = full_dataset_threshold(regimes, "berrating")
    full_co2_q80 = full_dataset_threshold(regimes, "co2rating")
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    hexbin = ax.hexbin(ratings["berrating"], ratings["co2rating"], gridsize=75, bins="log", mincnt=1, cmap="viridis")
    colorbar = fig.colorbar(hexbin, ax=ax)
    colorbar.set_label("Log10(record count)")
    ax.axvline(full_ber_q80, color=ROSE, ls="--", lw=1.5, label=f"BER q80 {full_ber_q80:.1f}")
    ax.axhline(full_co2_q80, color=GOLD, ls="--", lw=1.5, label=f"CO2 q80 {full_co2_q80:.1f}")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 250)
    ax.set_xlabel("BER rating (kWh/m2/year)")
    ax.set_ylabel("CO2 rating (kgCO2/m2/year)")
    ax.set_title("Figure 4.4: Relationship between BER rating and CO2 rating")
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, -0.02, "Note: axes are limited for readability; dashed lines show full-dataset top-20% thresholds used for disagreement/priority analysis.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_4_4_BER_CO2_relationship_hexbin",
        "Figure 4.4",
        "ber_priority_score_native_v1.parquet; ber_co2_threshold_regimes_native_v1.csv",
        "Previews why BER and CO2 overlap but are not identical technical signals.",
    )

    target_order = [
        TARGET_LABEL["high_ber_top_10_percent"],
        TARGET_LABEL["high_ber_top_20_percent"],
        TARGET_LABEL["high_co2_top_10_percent"],
        TARGET_LABEL["high_co2_top_20_percent"],
    ]
    plot_perf = hgb_test.copy()
    plot_perf["Target"] = pd.Categorical(plot_perf["target_name"].map(TARGET_LABEL), categories=target_order, ordered=True)
    plot_perf = plot_perf.sort_values("Target")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bars = ax.bar(plot_perf["Target"].astype(str), plot_perf["recall_at_top_20_percent"], color=[BLUE, BLUE, TEAL, TEAL], alpha=0.9)
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Recall@20%")
    ax.set_title("Figure 5.1: Recall@20 by target for selected HGB model")
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, plot_perf["recall_at_top_20_percent"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    save_figure(
        fig,
        "Figure_5_1_recall_at_20_by_target_HGB",
        "Figure 5.1",
        "model_a_classification_metrics_native_v1.csv",
        "Highlights the screening strength of the selected HGB model.",
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(len(plot_perf))
    width = 0.36
    pvals = plot_perf["precision_at_top_20_percent"].to_numpy()
    rvals = plot_perf["recall_at_top_20_percent"].to_numpy()
    ax.bar(x - width / 2, pvals, width, label="Precision@20%", color=BLUE)
    ax.bar(x + width / 2, rvals, width, label="Recall@20%", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_perf["Target"].astype(str), rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Metric value")
    ax.set_title("Figure 5.2: Precision and recall at top 20% selection")
    ax.legend(frameon=False)
    for x_position, value in zip(x - width / 2, pvals):
        ax.text(x_position, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    for x_position, value in zip(x + width / 2, rvals):
        ax.text(x_position, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    save_figure(
        fig,
        "Figure_5_2_precision_recall_at_20_HGB",
        "Figure 5.2",
        "model_a_classification_metrics_native_v1.csv",
        "Shows the screening tradeoff: moderate precision but high recall at the selected top-20% fraction.",
    )

    shap_plot = shap_cmp.sort_values("ber_rank", ascending=False)
    y = np.arange(len(shap_plot))
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.barh(y - 0.18, shap_plot["ber_top20_mean_abs_shap"], height=0.34, label="High BER top-20", color=BLUE)
    ax.barh(y + 0.18, shap_plot["co2_top20_mean_abs_shap"], height=0.34, label="High CO2 top-20", color=TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            wrap_label(FEATURE_LABEL.get(feature, feature), 24)
            for feature in shap_plot["feature_name"]
        ]
    )
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("Figure 5.3: SHAP global feature importance for BER and CO2 top-20 models")
    ax.legend(frameon=False, loc="lower right")
    fig.text(0.01, -0.02, "Note: SHAP explains fitted model predictions and should not be interpreted as causal effects.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_5_3_SHAP_global_feature_importance_BER_CO2_top20",
        "Figure 5.3",
        "model_a_shap_ber_vs_co2_comparison_native_v1.csv",
        "Connects model performance to interpretable housing-stock characteristics.",
    )

    county_plot = counties.head(15).sort_values("p1_share")
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.barh(county_plot["county_for_national_map"], county_plot["p1_share"], color=GREEN)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("P1 share of assessed BER records")
    ax.set_title("Figure 6.1: Highest county P1 shares under combined BER/CO2 score")
    for index, (_, row) in enumerate(county_plot.iterrows()):
        ax.text(row["p1_share"] + 0.004, index, f"{row['p1_share'] * 100:.1f}%", va="center", fontsize=8)
    ax.set_xlim(0, max(county_plot["p1_share"]) * 1.22)
    fig.text(0.01, -0.02, "Note: descriptive county aggregation only; not a final geographic allocation map.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_6_1_P1_share_by_county_top15",
        "Figure 6.1 / Table 6.6 alternative",
        "top_counties_by_p1_share_native_v1.csv",
        "Gives a paper-ready county summary when a map is not available or not desired.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True)
    axes[0].bar(priority_counts["priority_band"], priority_counts["mean_berrating"], color=BLUE)
    axes[0].set_title("Mean BER by priority band")
    axes[0].set_ylabel("Mean BER rating")
    axes[1].bar(priority_counts["priority_band"], priority_counts["mean_co2rating"], color=TEAL)
    axes[1].set_title("Mean CO2 by priority band")
    axes[1].set_ylabel("Mean CO2 rating")
    for ax in axes:
        ax.set_xlabel("Priority band")
    fig.suptitle("Figure 6.2: BER and CO2 gradient across priority-score bands")
    fig.text(0.01, -0.02, "Note: P1 is the highest technical priority band under the equal-weighted BER/CO2 score.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_6_2_priority_band_BER_CO2_gradient",
        "Chapter 6 support / optional figure",
        "priority_score_band_counts_native_v1.csv",
        "Visually demonstrates that P1-P5 bands separate higher and lower modelled technical risk.",
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(recovered_years["assessment_year"].astype(str), recovered_years["native_minus_xlsx"], color=BLUE, alpha=0.85, label="Recovered rows")
    ax1.set_ylabel("Recovered rows")
    ax1.tick_params(axis="x", rotation=45)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{int(x):,}"))
    ax2 = ax1.twinx()
    ax2.plot(
        recovered_years["assessment_year"].astype(str),
        recovered_years["percent_of_native_year_recovered"] / 100.0,
        color=ROSE,
        marker="o",
        lw=1.7,
        label="Percent of native-year rows recovered",
    )
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.set_ylabel("Percent recovered within year")
    ax1.set_title("Figure A1: Rows recovered by rebuilding from the native SEAI source")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left")
    fig.text(0.01, -0.03, "Note: recovered rows concentrate in years relevant to the temporal split, so xlsx outputs are proof-of-process only.", fontsize=9, color=GRAY)
    save_figure(
        fig,
        "Figure_A1_recovered_rows_by_assessment_year",
        "Appendix / data validation support",
        "recovered_rows_year_distribution_native_v1.csv",
        "Shows why the native rebuild materially matters for later-year analysis.",
    )

    existing_sens = SRC_FIGS / "model_a_2026_pre_post_performance_native_v1.png"
    if existing_sens.exists():
        dest = FIG_DIR / "Figure_A2_2026_pre_post_performance_sensitivity.png"
        shutil.copy2(existing_sens, dest)
        manifest.append(
            {
                "asset_path": str(dest.relative_to(OUT)),
                "asset_type": "figure_png",
                "draft_location": "Appendix / sensitivity support",
                "source": "model_a_2026_pre_post_performance_native_v1.png",
                "why_include": "Supports cautious interpretation of 2026 post-scale-change performance.",
                "notes": "Copied from final native_v1 figure output.",
            }
        )


def write_workbook_and_notes():
    xlsx_path = TAB_DIR / "Dissertation_Draft_Tables.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet, df in tables_for_workbook.items():
            df.to_excel(writer, sheet_name=sheet, index=False)
            worksheet = writer.book[sheet]
            worksheet.freeze_panes = "A2"
            for cells in worksheet.columns:
                max_length = max(len(str(cell.value)) if cell.value is not None else 0 for cell in cells)
                worksheet.column_dimensions[cells[0].column_letter].width = min(max(max_length + 2, 12), 55)

    manifest.append(
        {
            "asset_path": str(xlsx_path.relative_to(OUT)),
            "asset_type": "table_workbook",
            "draft_location": "All table locations",
            "source": "Curated CSV tables in this folder",
            "why_include": "Single workbook containing all curated tables for browsing/editing.",
            "notes": "Each sheet corresponds to one CSV table where Excel sheet-name limits allow.",
        }
    )

    captions = """# Captions and Insertion Notes

All assets in this folder are based on the final native_v1 outputs, not the earlier Excel/xlsx pilot pipeline. The safest wording throughout is "modelled BER/DEAP asset-performance outputs" and "technical screening/prioritisation".

## Main-text priorities

- Table 3.1: use to document the native-source cleaning pipeline.
- Figure 4.1: use in Section 4.2 to show right-skewed BER and CO2 outcomes.
- Figure 4.2: use in Section 4.3 to show the construction-period gradient.
- Figure 4.3: use in Section 4.4 to show high-CO2 heating-fuel categories.
- Figure 4.4 or Table 4.2/6.4: use to preview why BER and CO2 are related but not interchangeable.
- Table 5.1: use as the headline Model A performance table.
- Figure 5.2: use where the text explains screening logic: moderate precision, high recall.
- Figure 5.3 and Table 5.2: use for SHAP interpretability and the BER versus CO2 explanation bridge.
- Tables 6.1 to 6.5: use for priority-score construction, P1 profile, BER-only movement, disagreement and sensitivity.
- Figure 6.1 or Table 6.6: use one county summary, not both, unless space allows.

## Caution notes worth keeping in captions

- BER and CO2 values are modelled asset-performance outputs, not measured household energy use.
- EDA and SHAP results are descriptive/explanatory, not causal.
- County results are descriptive aggregations and should not be interpreted as final geographic policy allocation.
- The 2026 post-scale-change outputs are sensitivity evidence, while 2025 is the main test period.
"""
    (OUT / "Captions_and_Insertion_Notes.md").write_text(captions, encoding="utf-8")
    manifest.append(
        {
            "asset_path": "Captions_and_Insertion_Notes.md",
            "asset_type": "notes",
            "draft_location": "Whole dissertation",
            "source": "Draft 1 DISS.pdf and final native_v1 outputs",
            "why_include": "Gives concise insertion guidance and caption cautions.",
            "notes": "",
        }
    )

    readme = """# Dissertation Draft Tables and Charts

This folder is a curated insert pack for `Draft 1 DISS.pdf`, selected after reading the draft and matching its table/figure cues to the final native_v1 project outputs.

The bundle prioritises:

1. Native-source validation and cleaning evidence.
2. Chapter 4 EDA figures that motivate screening and ranking.
3. Chapter 5 Model A and SHAP performance/explainability outputs.
4. Chapter 6 BER/CO2 technical priority score tables and county summaries.
5. Appendix-ready sensitivity/audit evidence for the native rebuild and 2026 scale-change caveat.

## Contents

- `Figures/`: paper-ready PNG files plus SVG versions for generated charts.
- `Tables/`: individual CSV tables and `Dissertation_Draft_Tables.xlsx` containing all curated tables.
- `Captions_and_Insertion_Notes.md`: suggested insertion priorities and wording cautions.
- `manifest.csv`: source and rationale for every asset.

All main assets use final native_v1 outputs. The earlier Excel/xlsx outputs should remain proof-of-process only because the Excel source was truncated.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    manifest.append(
        {
            "asset_path": "README.md",
            "asset_type": "notes",
            "draft_location": "Folder overview",
            "source": "Generated bundle summary",
            "why_include": "Explains what the folder contains and how it was selected.",
            "notes": "",
        }
    )

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(OUT / "manifest.csv", index=False)
    return xlsx_path, manifest_df


def main():
    tables = load_tables()
    hgb_test, shap_cmp = make_tables(tables)
    make_figures(tables, hgb_test, shap_cmp)
    workbook, manifest_df = write_workbook_and_notes()
    print(f"Created: {OUT}")
    print(f"Figures: {len(list(FIG_DIR.glob('*')))} files")
    print(f"CSV tables: {len(list(TAB_DIR.glob('*.csv')))} files")
    print(f"Workbook: {workbook}")
    print(f"Manifest rows: {len(manifest_df)}")


if __name__ == "__main__":
    main()
