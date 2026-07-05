# Critical Dataset Integrity Review and Rebuild Plan

## 1. Why this review is needed

The current raw dataset used in the project is:

`data/raw/BERPublicsearch (DATASET).xlsx`

It contains 1,048,575 data rows and 211 columns. This is exactly Excel's maximum row capacity of 1,048,576 rows minus one header row. That is a critical warning sign. It strongly suggests the workbook may have been opened, saved, exported, or otherwise processed through Excel and silently truncated at Excel's row limit.

This matters because:

- unknown records may have been dropped,
- dropped records may not be random,
- the temporal split may be contaminated,
- the 2025 test set may be incomplete,
- the 2026 sensitivity holdout may be incomplete,
- all downstream EDA, Model A, and SHAP results may be affected.

Existing results remain useful as a pilot/proof-of-process. They show that the audit, cleaning, EDA, restricted screening, and SHAP workflow can run end to end. However, they must be treated as provisional until the full native SEAI dataset is loaded and compared.

No further modelling or technical priority scoring should proceed until this raw dataset integrity issue is resolved.

## 2. Immediate decision

The technical priority score will not be created yet.

The project must first verify the raw data source and rebuild from the native SEAI CSV/text file if necessary. The current xlsx-based EDA, Model A, and SHAP outputs are provisional pending that verification.

## 3. Data source correction

The required source correction is:

- Re-download the full SEAI BER Research Tool dataset.
- Keep the original downloaded zip file unchanged in `data/raw/`.
- Extract the native CSV/text file from the zip.
- Do not open or save the data in Excel.
- Load the native CSV/text file directly with Python using pandas, pyarrow, and chunked processing if needed.
- Build a new canonical parquet from the native file.

Suggested file naming:

- `data/raw/seai_ber_research_tool_native_download_YYYYMMDD.zip`
- `data/raw/BERPublicsearch_native.csv` or the exact extracted filename
- `data/interim/ber_canonical_all_columns_native_v1.parquet`
- `data/processed/ber_clean_existing_native_v1.parquet`

Do not overwrite:

- `data/interim/ber_canonical_all_columns.parquet`
- `data/processed/ber_clean_existing_v2.parquet`

The existing xlsx-based files should remain available for comparison, but they should not be used as final dissertation evidence if the native dataset has more rows.

## 4. Native raw-file audit tasks

Create a future script:

`src/12_audit_native_ber_download_v1.py`

Its job should be to:

- list files in `data/raw/`,
- identify `.zip`, `.csv`, `.txt`, `.xls`, and `.xlsx` files,
- report file sizes,
- detect whether the current source is xlsx, xls, csv, or txt,
- if a zip exists, list its contents without extracting destructively,
- identify the likely native BER CSV/text file,
- infer delimiter safely,
- count rows in the native file without Excel,
- count columns,
- report first and last few rows,
- report assessment-year distribution if `DateOfAssessment` or `assessment_year` can be parsed,
- report `TypeofRating` distribution,
- compare native row count against 1,048,575,
- write clear notes if no native file is found.

Expected outputs:

- `outputs/tables/native_raw_file_inventory_v1.csv`
- `outputs/tables/native_raw_row_count_check_v1.csv`
- `outputs/tables/native_raw_year_distribution_v1.csv`
- `reports/notes/native_raw_audit_v1_notes.md`

If no native CSV/text file is found, the notes should clearly say:

> Native SEAI CSV/text file not found. Re-download the zipped full dataset from the BER Research Tool and do not open/save it in Excel.

## 5. Rebuild plan if native file is larger

If the native file has more than 1,048,575 data rows:

- treat the current xlsx-based pipeline as truncated,
- rebuild canonical parquet from the native CSV/text source,
- rerun cleaning using the same documented cleaning logic,
- compare xlsx-based v2 against native-based cleaned data,
- rerun EDA,
- rerun Model A training,
- rerun SHAP,
- only then create the technical priority score.

Create these future scripts:

- `src/13_create_canonical_parquet_from_native_v1.py`
- `src/14_create_clean_dataset_from_native_v1.py`
- `src/15_compare_xlsx_v2_vs_native_v1.py`
- `src/16_rerun_eda_native_v1.py`
- `src/17_rerun_model_a_native_v1.py`
- `src/18_rerun_shap_native_v1.py`

The xlsx-based pipeline should be kept as a proof-of-process and comparison baseline, not deleted.

## 6. Comparison checks after rebuild

After building the native cleaned dataset, compare the xlsx-based and native-based data at dataset, split, and model levels.

Dataset-level checks:

- raw row count,
- raw column count,
- cleaned row count,
- percent retained,
- assessment-year range,
- records by assessment year,
- `TypeofRating` counts,
- `EnergyRating` counts,
- county counts,
- dwelling type counts,
- heating fuel counts,
- target means, medians, and skewness.

Temporal split checks:

- train, validation, test, and 2026 holdout counts,
- 2025 count comparison,
- 2026 count comparison,
- pre/post BER scale-change counts.

Model result checks:

- test prevalence for each binary target,
- precision@10 and precision@20,
- recall@10 and recall@20,
- PR-AUC / average precision,
- ROC-AUC,
- top-risk capture counts,
- regression R2, MAE, and RMSE.

The final dissertation should use the native-based results if the xlsx file is confirmed truncated.

## 7. Duplicate dwelling / reassessment leakage check

Add a required sensitivity check.

Problem:

The BER public dataset may contain multiple assessments for the same dwelling. Because there is no public address or MPRN identifier, exact deduplication may be impossible. However, the issue must be discussed and a proxy check should be run.

Create a future script:

`src/19_duplicate_feature_twin_leakage_check_v1.py`

It should:

- use the final modelling dataset,
- create a feature signature from:
  - `countyname`,
  - `dwellingtypedescr`,
  - `construction_period`,
  - `groundfloorarea_sq_m` rounded sensibly,
  - `mainspaceheatingfuel`,
  - `mainwaterheatingfuel`,
  - `year_of_construction` if available,
- count how many validation/test/2026 records have an exact or near-exact feature twin in the training set,
- report the fraction of test records with a training-set feature twin,
- optionally rerun key metrics on:
  - all test records,
  - test records without exact training-set feature twins.

Expected outputs:

- `outputs/tables/duplicate_feature_twin_leakage_check_v1.csv`
- `reports/notes/duplicate_feature_twin_leakage_check_v1_notes.md`

The notes should state:

> Perfect duplicate-dwelling identification is impossible without address/MPRN, but this proxy check helps assess whether repeated or near-identical dwelling records may inflate temporal generalisation.

## 8. Extreme target outlier sensitivity check

Add a required sensitivity check.

Problem:

The project is about high-priority dwellings, so removing extreme high BER/CO2 values must be justified carefully.

Create a future script:

`src/20_outlier_filter_sensitivity_check_v1.py`

It should compare:

- current strict cleaning thresholds:
  - `BerRating > 1500` removed,
  - `CO2Rating > 500` removed,
- a relaxed version:
  - keep more high-end observations unless physically impossible or clearly invalid,
- possibly a winsorised version:
  - cap extreme BER/CO2 values at the 99.9th percentile instead of removing.

Report:

- number of records affected,
- target threshold changes,
- top 10/20 target prevalence changes,
- Model A screening metric changes if feasible,
- whether conclusions materially change.

Expected outputs:

- `outputs/tables/outlier_filter_sensitivity_summary_v1.csv`
- `reports/notes/outlier_filter_sensitivity_v1_notes.md`

The notes should say:

> Outlier removal is not intended to remove genuine poor-performing dwellings. It targets implausible or distorting records. The sensitivity check tests whether conclusions depend on these thresholds.

## 9. Metrics patch for Model A

Add a required metrics patch.

Problem:

Lift@20 is mathematically redundant with recall@20 divided by the selected fraction. It can remain as a familiar targeting metric, but it should not be overemphasised.

Create a future script:

`src/21_model_a_metrics_patch_v1.py`

It should calculate and report for validation, test, and 2026 holdout.

For each binary target and model, report:

- realised positive prevalence in each split,
- precision@10,
- precision@20,
- recall@10,
- recall@20,
- PR-AUC / average precision,
- ROC-AUC,
- number selected at top 10 and top 20,
- number of positives captured at top 10 and top 20,
- base positive count,
- base positive rate.

It should explicitly note:

- lift@10 = recall@10 / 0.10,
- lift@20 = recall@20 / 0.20,
- therefore lift is useful as a communication metric but not independent from recall at a fixed screening fraction.

Expected outputs:

- `outputs/tables/model_a_metrics_patch_v1.csv`
- `reports/notes/model_a_metrics_patch_v1_notes.md`

## 10. 2026 pre/post scale-change check

Add a required check.

Create a future script:

`src/22_ber_2026_scale_change_numeric_check_v1.py`

It should:

- split 2026 records into pre-scale-change and post-scale-change using `flag_after_ber_scale_change`,
- compare:
  - row counts,
  - mean/median `berrating`,
  - mean/median `co2rating`,
  - `EnergyRating` distribution,
  - model performance if predictions are available,
- determine whether numeric `berrating` and `co2rating` appear stable or whether post-scale-change records differ materially.

Expected outputs:

- `outputs/tables/ber_2026_scale_change_numeric_check_v1.csv`
- `reports/notes/ber_2026_scale_change_numeric_check_v1_notes.md`

The notes should state:

> If the scale change affects only displayed BER class bands and not numeric berrating/co2rating, the numeric modelling target is less affected. If numeric fields shift, the 2026 holdout should be split into pre/post sensitivity results.

## 11. Priority-score bridge that must be added later

The priority-score chapter needs a clear bridge from Model A to the technical priority score:

- Model A answers whether low-information observable dwelling characteristics can screen for high modelled energy/CO2 cases.
- This matters because not all Irish dwellings have a BER record, and because screening may be useful before detailed assessment.
- The technical priority score is used where BER records do exist.
- The score should not be just "sort by BER".
- It should combine modelled energy demand and modelled CO2 because these can disagree, especially across fuel types.
- It should provide transparent banding, tie-handling, and sensitivity to energy-first versus CO2-first weighting.

Add a required future analysis:

**BER-vs-CO2 disagreement analysis**

Create a future script:

`src/23_ber_co2_disagreement_analysis_v1.py`

It should:

- compare BER percentile rank vs CO2 percentile rank,
- identify records high in BER but not CO2,
- identify records high in CO2 but not BER,
- summarise by heating fuel, dwelling type, construction period, and county,
- show why a combined score adds value beyond sorting by BER alone.

Expected outputs:

- `outputs/tables/ber_co2_disagreement_summary_v1.csv`
- `outputs/tables/ber_high_co2_low_archetypes_v1.csv`
- `outputs/tables/co2_high_ber_low_archetypes_v1.csv`
- `reports/notes/ber_co2_disagreement_analysis_v1_notes.md`

## 12. Baseline and encoding check

Add a required check:

- confirm LogisticRegression used one-hot encoded categorical variables,
- confirm HGB used ordinal-encoded categorical variables,
- if LogisticRegression used ordinal encoding by mistake, rerun it with one-hot encoding,
- state clearly that LogisticRegression is a sanity baseline and HGB is the selected non-linear screening model,
- add caution that SHAP/global importance for high-cardinality categorical variables can be biased and should be interpreted as model explanation, not causal feature importance.

Expected outputs:

- `outputs/tables/model_a_encoding_audit_v1.csv`
- `reports/notes/model_a_encoding_audit_v1_notes.md`

## 13. Literature citation check

Add to notes:

Double-check that the cited "Which homes, where first?" paper is real, correctly titled, correctly dated, and published in the stated venue before it anchors the methodology chapter.

Create future output:

- `reports/notes/literature_citation_verification_todo.md`

This should be completed before the methodology and literature review chapters are finalised.

## 14. Revised remaining work plan

Core remaining work, after raw data integrity is resolved:

1. Native raw-data audit.
2. Native canonical rebuild if needed.
3. Native cleaning rebuild.
4. Compare xlsx-based and native-based results.
5. Rerun EDA if row counts differ.
6. Rerun Model A if row counts differ.
7. Rerun SHAP if Model A changes.
8. Duplicate feature-twin leakage check.
9. Outlier sensitivity check.
10. Model A metrics patch.
11. 2026 pre/post scale-change numeric check.
12. BER-vs-CO2 disagreement analysis.
13. Technical priority score.
14. Results and discussion drafting.

Optional/future work only:

- Model B,
- clustering,
- dashboard,
- cost/equity extensions.

## 15. Final recommendation

The Excel truncation risk is the only current project blocker. Fixing it should be prioritised immediately.

The modelling and SHAP work already completed is valuable as a proof-of-process, but final dissertation results should be based on the native full dataset if the current xlsx file is confirmed truncated.

Until the native raw-data audit is complete:

- do not create the technical priority score,
- do not treat current EDA results as final,
- do not treat current Model A results as final,
- do not treat current SHAP results as final,
- keep all existing xlsx-based outputs as provisional comparison artifacts.
