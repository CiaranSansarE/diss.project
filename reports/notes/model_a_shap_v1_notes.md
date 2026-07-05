# Model A SHAP V1 Notes

## 1. Purpose

SHAP is used to interpret the selected Model A HistGradientBoostingClassifier screening models. The aim is to explain how the restricted low-information Model A prediction function ranks dwellings as high modelled BER/DEAP energy or CO2 cases.

## 2. Models explained

Main models:

- `high_ber_top_20_percent`
- `high_co2_top_20_percent`

Top-10 sensitivity models were also attempted: `high_ber_top_10_percent`, `high_co2_top_10_percent`

## 3. Data and sample

- Cleaned dataset: `data/processed/ber_clean_existing_v2.parquet`
- Modelling view after excluding `construction_age < 0`: 824,327 rows
- Training rows available for background sampling: 603,453
- Main split explained: 2025 test set (93,165 rows)
- SHAP background sample target: 1,000 rows
- SHAP 2025 test explanation sample target: 5,000 rows
- 2026 holdout/sensitivity rows: 46,441
- 2026 holdout SHAP sample target: 3,000 rows

## 4. Feature set

The six Model A features are:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`

No high-leakage BER output variables, detailed technical features, cost variables, equity variables, or post-outcome fields are used as predictors.

## 5. SHAP method

Saved fitted Model A pipelines were loaded from `outputs/models/`. The fitted preprocessing step was applied to the sampled raw Model A features so that SHAP explained the same transformed inputs used by the HistGradientBoostingClassifier estimator. TreeExplainer was attempted first; if it was not compatible, a general SHAP explainer was attempted. Permutation importance was also calculated on a 10,000-row 2025 test sample for the two main top-20 models as a robustness check.

Categorical SHAP direction should be interpreted cautiously because categorical variables are ordinal encoded before the HGB estimator. The global importance rankings are more suitable for the dissertation narrative than claims about exact category-level marginal effects.

## 6. Main global importance findings

Top SHAP features for `high_ber_top_20_percent`:

- `construction_period`: mean |SHAP| 1.788943 (rank 1)
- `mainwaterheatingfuel`: mean |SHAP| 0.861948 (rank 2)
- `dwellingtypedescr`: mean |SHAP| 0.352262 (rank 3)
- `mainspaceheatingfuel`: mean |SHAP| 0.346840 (rank 4)
- `groundfloorarea_sq_m`: mean |SHAP| 0.342515 (rank 5)

Top SHAP features for `high_co2_top_20_percent`:

- `construction_period`: mean |SHAP| 1.707576 (rank 1)
- `mainwaterheatingfuel`: mean |SHAP| 0.822168 (rank 2)
- `groundfloorarea_sq_m`: mean |SHAP| 0.698372 (rank 3)
- `mainspaceheatingfuel`: mean |SHAP| 0.424385 (rank 4)
- `dwellingtypedescr`: mean |SHAP| 0.353760 (rank 5)

The comparison table `outputs/tables/model_a_shap_ber_vs_co2_comparison_v1.csv` records similarities and differences between the BER and CO2 top-20 rankings.

## 7. Feature-risk patterns

Headline feature-risk patterns from the 2025 test split:

- `construction_period`: highest headline mean predicted probability is `pre_1900` (0.6084).
- `construction_period`: highest headline mean predicted probability is `pre_1900` (0.5844).
- `mainspaceheatingfuel`: highest headline mean predicted probability is `Solid Multi-Fuel` (0.9292).
- `dwellingtypedescr`: highest headline mean predicted probability is `Top-floor apartment` (0.2873).
- `groundfloorarea_sq_m`: highest headline mean predicted probability is `under_50` (0.5110).
- `groundfloorarea_sq_m`: highest headline mean predicted probability is `under_50` (0.4441).

These patterns describe associations in modelled BER/DEAP outcomes and fitted model predictions. They are not causal retrofit effects.

## 8. Top-risk profiles

The top predicted 20 percent for `high_ber_top_20_percent` contains 18,633 test rows, with mean BER 313.60, median BER 280.52, mean CO2 71.20, and median CO2 59.60.

The top predicted 20 percent for `high_co2_top_20_percent` contains 18,633 test rows, with mean BER 315.42, median BER 280.47, mean CO2 74.63, and median CO2 63.71.

The detailed distribution table is saved to `outputs/tables/model_a_top_risk_profile_v1.csv`.

## 9. Interpretation caution

SHAP explains the fitted Model A prediction function. SHAP values are not causal effects. BER and CO2 are modelled asset-performance outputs, not measured household energy use. The model does not predict actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

SHAP failures or fallbacks:

- None

## 10. Dissertation wording

The SHAP results indicate which low-information dwelling characteristics contributed most to the restricted screening model's prioritisation of high modelled energy and CO2 cases. Rather than showing causal retrofit effects, these results explain how the fitted screening model uses observable BER features to rank dwellings. This supports the dissertation's decision-support aim: to test whether a small set of transparent features can identify high-priority technical cases before detailed retrofit appraisal.

For the BER-based technical prioritisation framework, the explainability results provide a transparent bridge between model performance and substantive interpretation. If construction period, dwelling type, floor area and heating-fuel variables dominate the fitted rankings, the dissertation can argue that Model A is drawing on intelligible housing characteristics rather than opaque high-leakage BER outputs.

The CO2 and BER screening models should be discussed together but not treated as identical. Differences in feature importance can be used to explain why high modelled energy demand and high modelled emissions are related but distinct technical prioritisation targets.

## 11. Next step

- Review SHAP and permutation outputs.
- Decide the final Model A narrative.
- Create the BER-based technical priority score.
- Optionally run a lightweight Model B benchmark later.
