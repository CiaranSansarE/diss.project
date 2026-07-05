# Duplicate Feature-Twin Leakage Check Native V1 Notes

## 1. Purpose

This is a proxy check for possible repeated or near-identical dwelling records across temporal splits in the native_v1 BER dataset. It estimates how often validation, test and 2026 holdout records share identical feature signatures with the training period.

## 2. Why Perfect Deduplication Is Impossible

The public BER data does not include a public address or public MPRN, so exact duplicate-dwelling identification is not possible. This check cannot prove that the same physical dwelling appears across splits.

## 3. Signatures Tested

- Signature A, `main_model_signature`: county, dwelling type, construction period, rounded floor area, main space-heating fuel and main water-heating fuel.
- Signature B, `stricter_signature`: Signature A plus year of construction.
- Signature C, `loose_signature`: county, dwelling type, construction period, floor-area band, main space-heating fuel and main water-heating fuel.

## 4. Main Findings

Modelling rows: 1,151,173. Split counts are train 855,030, validation 108,362, test 123,994, and 2026 holdout 63,787.

Percent of rows with a training-set feature twin:

- `main_model_signature`: validation 77.21%; test 76.71%; sensitivity_holdout 68.00%
- `stricter_signature`: validation 41.74%; test 40.42%; sensitivity_holdout 36.67%
- `loose_signature`: validation 97.98%; test 97.72%; sensitivity_holdout 88.63%

For test rows, Signature A is 76.71%, Signature B is 40.42%, and Signature C is 97.72%. The main-signature test twin rate is high enough to report as a material sensitivity issue. The stricter and looser signatures provide lower and upper proxy bounds around the main feature-set definition.

## 5. Target-Profile Comparison

For Signature A test rows:

- `mean_berrating` differs by -1.0594 (without twin minus with twin; small difference).
- `mean_co2rating` differs by -0.9593 (without twin minus with twin; small difference).

Rows with and without feature twins should be compared before interpreting model performance as fully independent temporal generalisation.

## 6. Model-Performance Sensitivity

Performance sensitivity based on saved HGB top-20 predictions:

- `high_ber_top_20_percent`: no-twin test minus all-test recall@20 = 0.0088; PR-AUC difference = 0.1159
- `high_co2_top_20_percent`: no-twin test minus all-test recall@20 = -0.0093; PR-AUC difference = 0.1256

Saved prediction files and HGB probability columns were available.

## 7. Interpretation

This does not prove whether the same physical dwelling appears across splits, but it provides a transparent sensitivity check for feature-level temporal leakage risk. A high feature-twin rate would mean Model A may partly benefit from recurring combinations of low-information characteristics, even when exact dwelling repeats cannot be identified.

## 8. Dissertation Wording

Because the public BER dataset does not contain a direct dwelling identifier such as an address or MPRN, repeated assessments of the same dwelling cannot be perfectly removed. To assess the risk that temporal performance was inflated by repeated or near-identical dwellings across train and test periods, a feature-twin sensitivity check was conducted. This check created proxy dwelling signatures from the restricted Model A feature set and measured whether validation/test records shared identical signatures with training records.

The results should be presented as a proxy leakage sensitivity analysis rather than a definitive deduplication exercise. Where performance remains similar for records without a training-set feature twin, this supports the robustness of the temporal screening results; where performance differs materially, the dissertation should report that limitation explicitly.

## 9. Next Step

Run the outlier-filter sensitivity check before creating the final technical priority score.
