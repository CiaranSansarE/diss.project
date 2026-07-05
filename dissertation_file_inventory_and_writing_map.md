# Dissertation File Inventory and Writing Map

Project: BER-based technical prioritisation framework for Irish residential retrofit using the SEAI BER dataset.

## Source of truth

Use these as the main working sources for drafting:

1. `Pasted text(5).txt`
   - Best compact project brief.
   - Contains the title, research question, scope limits, final story, key results, wording discipline, and recommended chapter order.
   - Use as the main "do not drift" document.

2. `final_analysis_review_native_v1.md`
   - Best full analysis synthesis.
   - Use for final claims, chapter structure, headline numbers, supported/unsupported claims, and appendix discipline.
   - Treat as the main analysis source of truth.

3. `audit_report_native_v1.md`
   - Best source for verification, examiner-risk handling, and limitations.
   - Use especially for duplicate records, leakage checks, reproducibility gaps, metric verification, and cautious wording.

4. `Pasted markdown.md`
   - Dissertation writing plan and working skeleton.
   - Use for writing sequence and chapter structure.

5. `Pasted text(4).txt`
   - Existing working draft.
   - Use as a draft scaffold only. It must be checked against final native_v1 figures before reusing any sentence or number.

## Chapter-by-chapter evidence map

### Chapter 1: Introduction

Use:

- `Pasted text(5).txt`
- `final_analysis_review_native_v1.md`
- `Pasted markdown.md`
- `Prioritising Residential Retrofits in Ireland.pdf`
- `Literature Review Blueprint for Prioritising Irish Residential Retrofits.pdf`

Purpose:

- Establish the retrofit prioritisation problem.
- State the narrowed BER-based technical scope.
- Present the research question.
- Explain contribution: native data rebuild, low-information screening, SHAP explainability, and combined BER/CO2 technical priority score.

Careful wording:

- Say "modelled BER/DEAP asset-performance outputs".
- Say "technical prioritisation" and "screening".
- Do not imply measured household energy use, actual savings, cost-effectiveness, equity targeting, or causal effects.

### Chapter 2: Literature Review

Use:

- `Literature Review Blueprint for Prioritising Irish Residential Retrofits.pdf`
- `Prioritising Residential Retrofits in Ireland.pdf`
- `Pasted markdown.md`
- `Pasted text(4).txt`

Purpose:

- Policy context: Irish retrofit targets and BER/DEAP context.
- Data validity: BER data quality, validation, defaults, duplicates, and truncation risk.
- Performance gap: BER/EPC outputs are not measured usage.
- Methods: explainable ML, SHAP, prioritisation/ranking, transparent decision support.

Status:

- Needs source verification before final submission.
- The file `Pasted text(5).txt` specifically flags these sources for verification: "Which homes, where first?", Raushan et al., Coyne and Denny, Hardy and Glew, Pasichnyi et al., Ahern et al., SEAI DEAP/BER documentation, and Irish Government retrofit targets.

### Chapter 3: Data and Methodology

Use:

- `cleaning_native_v1_notes.md`
- `native_canonical_extract_v1_notes.md`
- `native_raw_audit_v1_notes.md`
- `xlsx_v2_vs_native_v1_comparison_notes.md`
- `native_vs_excel_raw_row_count_comparison_v1.csv`
- `native_clean_vs_xlsx_v2_summary_comparison_v1.csv`
- `clean_sample_summary_native_v1.csv`
- `cleaning_log_native_v1.csv`
- `feature_group_inventory_native_v1.csv`
- `model_a_screening_native_v1_notes.md`
- `model_a_train_thresholds_native_v1.csv`
- `audit_report_native_v1.md`

Key facts to use:

- Native raw rows: 1,411,418.
- Old Excel/xlsx rows: 1,048,575.
- Additional rows recovered from native source: 362,843.
- Final cleaned existing-dwelling dataset: 1,151,242 rows and 248 columns.
- Retained: 81.566340%.
- Modelling view after excluding negative construction age: 1,151,173 rows.
- Model A split: train 855,030; validation 108,362; test 123,994; 2026 sensitivity holdout 63,787.
- Model A features: `countyname`, `dwellingtypedescr`, `construction_period`, `groundfloorarea_sq_m`, `mainspaceheatingfuel`, `mainwaterheatingfuel`.
- Training-derived thresholds: BER top 10 = 402.57; BER top 20 = 313.44; CO2 top 10 = 97.85; CO2 top 20 = 73.16.

Warning:

- `model_a_temporal_split_final_v1.csv` contains older v2-sized split counts and should not be used as final native evidence.
- `model_a_design_v1.md` is useful for early design rationale but is superseded by native_v1 notes for final counts and final feature decisions.

### Chapter 4: Exploratory Data Analysis

Use:

- `eda_native_v1_notes.md`
- `eda_native_v1_dataset_overview.csv`
- `eda_numeric_summary_native_v1.csv`
- `eda_by_construction_period_native_v1.csv`
- `eda_by_mainwaterheatingfuel_native_v1.csv`
- `eda_by_dwelling_type_v2.csv` only if no native dwelling-type table is available, and mark as needing caution/check.
- `eda_ber_co2_disagreement_preview_native_v1.csv`

Key facts to use:

- BER mean 233.8933; median 202.3200; skewness 2.5480.
- CO2 mean 53.4915; median 44.3500; skewness 3.4663.
- Older construction periods have higher modelled BER and CO2.
- Highest mean CO2 heating categories include Sod Peat, Manufactured Smokeless Fuel, Solid Multi-Fuel, House Coal, and Heating Oil.
- County patterns are descriptive only and must not be treated as direct policy allocation evidence.

Potential gap:

- A native dwelling-type CSV was not visible in the available flat file list. If dwelling-type results are important in the final EDA chapter, verify from notes or regenerate/export the native table before final submission.

### Chapter 5: Model A Screening and Explainability

Use:

- `model_a_screening_native_v1_notes.md`
- `model_a_classification_metrics_native_v1.csv`
- `model_a_screening_metrics_native_v1.csv`
- `model_a_model_comparison_summary_native_v1.csv`
- `model_a_train_thresholds_native_v1.csv`
- `model_a_shap_native_v1_notes.md`
- `model_a_shap_global_importance_native_v1.csv`
- `model_a_shap_ber_vs_co2_comparison_native_v1.csv`
- `model_a_feature_risk_summary_native_v1.csv`
- `model_a_top_risk_profile_native_v1.csv`
- `duplicate_feature_twin_leakage_check_native_v1_notes.md`
- `duplicate_feature_twin_summary_native_v1.csv`
- `duplicate_feature_twin_model_performance_native_v1.csv`
- `model_a_2026_pre_post_scale_change_metrics_native_v1.csv`
- `audit_report_native_v1.md`

Headline Model A test results:

- HGB selected as the primary screening model.
- High BER top 10: recall@20 about 0.8205; PR-AUC 0.5144; ROC-AUC 0.9223.
- High BER top 20: recall@20 about 0.6783; PR-AUC 0.5828; ROC-AUC 0.8973.
- High CO2 top 10: recall@20 about 0.8826; PR-AUC 0.5634; ROC-AUC 0.9379.
- High CO2 top 20: recall@20 about 0.7485; PR-AUC 0.6180; ROC-AUC 0.9128.

Headline SHAP results:

- For BER top 20, top features are construction period, main water heating fuel, floor area, dwelling type, and main space heating fuel.
- For CO2 top 20, top features are construction period, main water heating fuel, floor area, main space heating fuel, and dwelling type.

Careful wording:

- Model A is a screening model, not an exact BER calculator.
- SHAP explains model predictions, not causal effects.
- Categorical variables were ordinal encoded for HGB, so global feature importance is safer than precise category-level effect claims.

### Chapter 6: Technical Priority Score

Use:

- `final_analysis_review_native_v1.md`
- `Pasted text(5).txt`
- `eda_ber_co2_disagreement_preview_native_v1.csv`
- priority-score results described in `final_analysis_review_native_v1.md`

Key facts to use:

- Priority score formula: `priority_score = 0.5 * BER percentile rank + 0.5 * CO2 percentile rank`.
- P1 = highest-priority top 20%.
- P1 count: 230,249 rows.
- P1 mean BER: 443.1.
- P1 mean CO2: 109.70.
- BER and CO2 identify overlapping but not identical priority groups.
- High on exactly one of BER or CO2: about 65,700 dwellings.
- Compared with BER-only ranking, 17,751 dwellings enter P1 and 17,735 leave P1.

Potential gap:

- A separate `priority_score_native_v1_notes.md` file is referenced in the README but was not visible in the flat file list. The priority-score details are still present in `final_analysis_review_native_v1.md` and `Pasted text(5).txt`, but the missing note/table should be located or re-exported if available.

### Chapter 7: Discussion and Limitations

Use:

- `final_analysis_review_native_v1.md`
- `audit_report_native_v1.md`
- `duplicate_feature_twin_leakage_check_native_v1_notes.md`
- `Pasted text(5).txt`

Main limitations to discuss:

- BER/CO2 are modelled asset-performance outputs, not measured household energy use.
- No actual retrofit savings, cost, equity, or fuel-poverty data.
- No causal interpretation of dwelling characteristics.
- Public BER data lacks address/MPRN, so exact dwelling-level deduplication is impossible.
- Audit found exact full-row duplicates: 16,402 duplicate records with 10,211 surplus duplicates, about 1.42% of cleaned data.
- Exact duplicates do not span temporal splits, but may act as small hidden sample weights.
- 2026 post-scale-change CO2 performance should be treated cautiously.
- Feature-twin rate is high because the six-feature space is deliberately coarse.

Recommended final patch:

- Recompute 2025 test metrics after dropping exact full-row duplicates from the test set only. No retraining needed.
- Fix the requirements/environment file to include scikit-learn, scipy, shap, joblib, and threadpoolctl.

### Chapter 8: Conclusion

Use:

- `final_analysis_review_native_v1.md`
- `Pasted text(5).txt`
- completed drafts of Chapters 3-7

Conclusion should answer:

- Which dwelling characteristics best explain high modelled BER/CO2 technical risk?
- Can low-information BER features support transparent screening?
- Why does the combined BER/CO2 score add value over BER-only sorting?
- What future work is needed before policy allocation: cost, equity, measured use, dwelling identifiers, and feasibility data.

## Files to treat as final or near-final

- `Pasted text(5).txt`
- `final_analysis_review_native_v1.md`
- `audit_report_native_v1.md`
- `cleaning_native_v1_notes.md`
- `eda_native_v1_notes.md`
- `model_a_screening_native_v1_notes.md`
- `model_a_shap_native_v1_notes.md`
- `duplicate_feature_twin_leakage_check_native_v1_notes.md`
- `xlsx_v2_vs_native_v1_comparison_notes.md`
- `native_vs_excel_raw_row_count_comparison_v1.csv`
- `native_clean_vs_xlsx_v2_summary_comparison_v1.csv`
- `clean_sample_summary_native_v1.csv`
- `cleaning_log_native_v1.csv`
- `eda_native_v1_dataset_overview.csv`
- `eda_numeric_summary_native_v1.csv`
- `eda_by_construction_period_native_v1.csv`
- `eda_by_mainwaterheatingfuel_native_v1.csv`
- `eda_ber_co2_disagreement_preview_native_v1.csv`
- `model_a_train_thresholds_native_v1.csv`
- `model_a_screening_metrics_native_v1.csv`
- `model_a_classification_metrics_native_v1.csv`
- `model_a_model_comparison_summary_native_v1.csv`
- `model_a_shap_global_importance_native_v1.csv`
- `model_a_shap_ber_vs_co2_comparison_native_v1.csv`
- `duplicate_feature_twin_summary_native_v1.csv`
- `duplicate_feature_twin_model_performance_native_v1.csv`
- `model_a_2026_pre_post_scale_change_metrics_native_v1.csv`
- `model_a_feature_risk_summary_native_v1.csv`
- `model_a_top_risk_profile_native_v1.csv`
- `feature_group_inventory_native_v1.csv`

## Files to use cautiously or as proof-of-process only

- `model_a_design_v1.md`: early design note using old v2 counts and an earlier feature list that included ventilation method. Do not use final counts from this file.
- `model_a_temporal_split_final_v1.csv`: contains old v2-sized split counts; do not use for final native Model A split.
- `pre_eda_validation_v2_notes.md`: useful for project development history and leakage thinking, but superseded by native_v1 outputs.
- `eda_v2_notes.md`, `eda_v2_dataset_overview.csv`, `eda_numeric_summary_v2.csv`, `eda_by_construction_period_v2.csv`, `eda_by_dwelling_type_v2.csv`, `eda_by_mainspaceheatingfuel_v2.csv`, `eda_temporal_split_counts_option_b_v2.csv`: old xlsx/v2 work. Use only as proof-of-process unless native equivalents are unavailable and the number is rechecked.
- `model_a_screening_v1_notes.md`, `model_a_classification_metrics_v1.csv`, `model_a_screening_metrics_v1.csv`, `model_a_model_comparison_summary_v1.csv`, `model_a_shap_v1_notes.md`, `model_a_shap_global_importance_v1.csv`, `model_a_regression_metrics_v1.csv`: old proof-of-process modelling outputs.
- `Pasted text.txt`: hospital waiting-list dissertation material, not part of the current BER retrofit dissertation.
- `Pasted text(1).txt`: early topic scouting prompt, useful only for background.
- `Pasted text(2).txt` and `Pasted text(3).txt`: implementation plans for later native phases, useful as process record but not final dissertation evidence.

## Immediate next writing move

Start with Chapter 3: Data and Methodology.

Reason:

- It is the most settled chapter.
- It lets the dissertation establish the native rebuild, cleaning rules, temporal split, target construction, leakage control, Model A design, SHAP method, and priority-score construction before interpreting results.
- It also forces the remaining inconsistencies to surface early.

Suggested Chapter 3 sections:

1. Data source and BER/DEAP scope.
2. Excel truncation discovery and native rebuild.
3. Cleaning and validation.
4. Final cleaned dataset and modelling view.
5. Model A design and leakage control.
6. Temporal split and training-derived thresholds.
7. Model selection and evaluation metrics.
8. SHAP explainability method.
9. Priority-score construction.
10. Reproducibility and audit notes.

## Missing or unresolved before final submission

1. Verify literature sources and references before finalising Chapter 2.
2. Locate or recreate `priority_score_native_v1_notes.md` if it exists in the original project.
3. Locate or recreate final priority-score sensitivity CSV tables if available.
4. Locate or recreate a native dwelling-type EDA table if needed.
5. Run the duplicate test-set sensitivity patch recommended by the audit.
6. Update the environment/requirements record.
7. Decide which figures/tables belong in the main text versus appendices.

