# EDA V2 Notes

## Dataset used

EDA v2 uses `data/processed/ber_clean_existing_v2.parquet`.

## Scope reminder

`berrating` and `co2rating` are modelled BER/DEAP asset-performance outputs, not measured household energy use. Results should be described as BER-based technical evidence for retrofit prioritisation, not as actual household energy consumption, actual retrofit savings, cost-effectiveness, or equity.

`energyrating` is a descriptive BER class only. It should not be used as a predictor.

## Key dataset facts

- Rows: 824,395
- Columns: 245
- Assessment-year range: 2009-2026
- Post-scale-change records: 4,211 (0.510799%)
- 2026 records: 46,441 (5.633343%)
- Mean `berrating`: 229.2860
- Median `berrating`: 199.3200
- Mean `co2rating`: 52.6317
- Median `co2rating`: 43.9100

## Target distribution observations

`berrating` and `co2rating` both have means above their medians, which indicates remaining right tails in the cleaned dataset. Skewness is 2.5160 for `berrating` and 3.4211 for `co2rating`. Floor area skewness is 2.0317.

The remaining right tails mean later modelling should consider target transformations, robust metrics, or ranking-oriented evaluation. For Model A, top-risk recall and lift may be more relevant than R2 alone.

## Dwelling type patterns

Highest mean `berrating` dwelling types:

- Basement Dwelling (326.87)
- Apartment (296.52)
- House (271.84)
- Top-floor apartment (261.97)
- Ground-floor apartment (251.04)

Lowest mean `berrating` dwelling types:

- Mid-floor apartment (200.46)
- Semi-detached house (217.51)
- Detached house (224.77)
- Maisonette (226.45)
- Mid-terrace house (237.66)

Highest mean `co2rating` dwelling types:

- Apartment (68.59)
- House (68.52)
- Basement Dwelling (63.54)
- Detached house (56.04)
- End of terrace house (54.25)

## Construction period patterns

Highest mean `berrating` construction periods:

- pre_1900 (386.90)
- 1900_1944 (362.42)
- 1945_1978 (268.78)
- 1979_1993 (220.21)
- 1994_2005 (188.97)

Lowest mean `berrating` construction periods:

- 2021_plus (54.28)
- 2012_2020 (65.29)
- 2006_2011 (150.76)
- 1994_2005 (188.97)
- 1979_1993 (220.21)

Highest mean `co2rating` construction periods:

- pre_1900 (90.96)
- 1900_1944 (85.61)
- 1945_1978 (62.62)
- 1979_1993 (51.84)
- 1994_2005 (42.07)

## Heating fuel patterns

Main space-heating fuel categories associated with the highest mean `co2rating`:

- Sod Peat (169.46)
- Peat Briquettes (162.66)
- Manufactured Smokeless Fuel (155.23)
- House Coal (154.92)
- Solid Multi-Fuel (153.08)

These are BER-based emissions patterns. They should not be interpreted as household emissions behaviour without measured-use data.

## County patterns

Top counties by mean `berrating`:

- Dublin 23 (368.09)
- Dublin 7 (292.23)
- Dublin 6 (286.85)
- Dublin 3 (270.59)
- Dublin 21 (269.72)

Top counties by mean `co2rating`:

- Dublin 23 (102.69)
- Co. Roscommon (65.02)
- Co. Offaly (64.79)
- Co. Leitrim (64.05)
- Co. Mayo (63.02)

County comparisons may reflect dwelling mix, heating fuel, construction age, floor area, assessment timing, and sample composition. They should not be interpreted as purely geographic effects before modelling controls are applied.

## Temporal split

Option B is used as the provisional split:

- train: 603,503 rows (73.21%)
- validation: 81,286 rows (9.86%)
- test: 93,165 rows (11.30%)
- sensitivity_holdout: 46,441 rows (5.63%)

This split looks viable for EDA and later modelling because 2025 can serve as the main test year while 2026 is kept as a sensitivity/holdout period.

## BER 2026 scale-change

The cleaned v2 dataset contains 46,441 records from 2026 and 4,211 records after the 24 May 2026 BER display-scale change.

Because post-scale-change records are concentrated in 2026, the current recommendation is to treat 2026 as a sensitivity/holdout period unless the supervisor advises otherwise.

## Model A feature readiness

Model A restricted-feature missingness:

- countyname: 0 missing (0.0%)
- dwellingtypedescr: 0 missing (0.0%)
- year_of_construction: 0 missing (0.0%)
- construction_age: 0 missing (0.0%)
- construction_period: 0 missing (0.0%)
- groundfloorarea_sq_m: 0 missing (0.0%)
- floor_area_band: 0 missing (0.0%)
- mainspaceheatingfuel: 12415 missing (1.505953%)
- mainwaterheatingfuel: 12415 missing (1.505953%)
- ventilationmethod: 439 missing (0.053251%)
- assessment_year: 0 missing (0.0%)

Model A restricted-feature cardinality:

- countyname: 55 unique values
- dwellingtypedescr: 11 unique values
- year_of_construction: 265 unique values
- construction_age: 272 unique values
- construction_period: 8 unique values
- groundfloorarea_sq_m: 50480 unique values
- floor_area_band: 6 unique values
- mainspaceheatingfuel: 18 unique values
- mainwaterheatingfuel: 18 unique values
- ventilationmethod: 6 unique values
- assessment_year: 18 unique values

Model A features appear ready for EDA review, with any high-cardinality or missingness issues to be handled during modelling preparation.

## Leakage warning

High-leakage features should not be used as predictors. This includes `energyrating`, `berrating`, `co2rating`, `epc`, `cpc`, delivered-energy components, primary-energy components, and CO2 output components. They are targets, rating outputs, or direct BER/DEAP calculation outputs.

## Next steps after EDA

1. Interpret EDA findings.
2. Finalise Model A feature whitelist.
3. Finalise target transformation/ranking strategy.
4. Build Model A screening model.
5. Build Model B explanatory model later.
6. Then proceed to SHAP, clustering, and the technical priority score.
