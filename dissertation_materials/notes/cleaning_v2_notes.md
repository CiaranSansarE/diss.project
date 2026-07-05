# Cleaning V2 Notes

## Context

Cleaned dataset v2 was created from the canonical all-column Parquet extract rather than the earlier narrow selected extract. This keeps future EDA, cleaning, modelling, SHAP, clustering, and sensitivity analysis from being locked into the pre-EDA v1 column subset.

No raw Excel file was modified, no model was built, and no charts were created.

## How V2 Differs From V1

- V2 starts from `data/interim/ber_canonical_all_columns.parquet`.
- V2 preserves all canonical raw columns plus helper and engineered fields.
- V2 adds `feature_group_inventory_v2.csv` to document restricted, technical, high-leakage, clustering, and priority-score uses.
- V2 keeps post-2026 BER display-scale-change records but flags them for later sensitivity analysis.

## Run Summary

- Input file: `data\interim\ber_canonical_all_columns.parquet`
- Starting rows: 1,048,575
- Final cleaned rows: 824,395
- Percent retained: 78.620509%
- Output columns: 245
- `flag_after_ber_scale_change` records: 4,211 (0.510799%)

## Methodology Correction

`BerRating` and `CO2Rating` are BER/DEAP-calculated outputs. Models using detailed BER technical inputs may reconstruct the calculation logic rather than provide independent prediction. V2 therefore supports two later model types: a restricted low-information screening model and a full technical explanatory model.

High-leakage variables are flagged because they directly or indirectly encode BER calculation outputs. They should not be used as ordinary predictors in the restricted screening model.

Detailed BER variables such as U-values, efficiencies, geometry, ventilation, and system fields may be used in the full technical model, but results should be interpreted as explanation of BER/DEAP relationships rather than independent prediction of real-world energy use.

## Scale-Change Handling

Records after the 2026 BER display-scale change are retained in v2, but `flag_after_ber_scale_change` marks them for later sensitivity analysis. EDA can use the full cleaned v2 dataset, while modelling feature selection must respect leakage-risk categories.

## Outputs

- `data\processed\ber_clean_existing_v2.parquet`
- `data\processed\ber_clean_existing_v2_sample_50000.csv`
- `outputs\tables\column_name_mapping_v2.csv`
- `outputs\tables\cleaning_log_v2.csv`
- `outputs\tables\cleaning_rationale_v2.csv`
- `outputs\tables\clean_sample_summary_v2.csv`
- `outputs\tables\clean_energy_rating_counts_v2.csv`
- `outputs\tables\clean_dwelling_type_counts_v2.csv`
- `outputs\tables\clean_heating_fuel_counts_v2.csv`
- `outputs\tables\feature_group_inventory_v2.csv`
- `reports\notes\cleaning_v2_notes.md`
