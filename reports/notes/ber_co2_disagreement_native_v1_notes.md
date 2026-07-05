# BER vs CO2 Disagreement Analysis Native V1 Notes

## 1. Purpose

Profiles the dwellings where the BER (energy) and CO2 (emissions) top-20% views disagree,
to establish whether a combined BER+CO2 priority score is justified over sorting by BER
alone. Script: `src/22_ber_co2_disagreement_native_v1.py`.

## 2. Threshold Regime - Read This First

This analysis uses FULL-DATASET top-20% quantiles over all 1,151,242 cleaned
native_v1 rows. This is the descriptive / priority-score regime and is deliberately
DISTINCT from Model A's training-period thresholds (learned from assessment years
<= 2023 only and applied unchanged to later splits). Both threshold sets, side by side
(full table: `outputs/tables/ber_co2_threshold_regimes_native_v1.csv`):

| Measure | Quantile | Full-dataset value | Training-period value |
|---|---|---|---|
| berrating | 0.80 | 299.40 | 313.44 |
| berrating | 0.90 | 388.13 | 402.57 |
| co2rating | 0.80 | 69.47 | 73.16 |
| co2rating | 0.90 | 92.79 | 97.85 |

The full-dataset values are lower because later assessment years (better-rated stock)
are included in the basis. Cell membership itself uses the percentile-rank definition
(rank >= 0.80, average ties), reproducing the EDA logic exactly.

## 3. (2.1) Four-Cell Classification

Counts verified exactly against the expected values and the existing EDA preview:

- `low_both_or_middle`: 888,165 rows (77.15%), mean BER 177.2, mean CO2 38.53
- `high_both`: 197,377 rows (17.14%), mean BER 463.8, mean CO2 115.90
- `high_ber_not_high_co2`: 32,856 rows (2.85%), mean BER 337.6, mean CO2 61.00
- `high_co2_not_high_ber`: 32,844 rows (2.85%), mean BER 282.1, mean CO2 75.44

Table: `outputs/tables/ber_co2_disagreement_cells_native_v1.csv`.

## 4. (2.2) Off-Diagonal Cell Profiles

Each off-diagonal cell vs the overall population (full profiles with every category,
share comparison, and over-representation ratio:
`outputs/tables/ber_co2_disagreement_profile_high_ber_only_native_v1.csv` and
`..._high_co2_only_native_v1.csv`).

### high_ber_not_high_co2 (high energy demand, not high emissions)

Most over-represented characteristics (min 1% cell share):

- mainspaceheatingfuel = `Wood Logs`: 1.03% of cell vs 0.05% of population (x19.33)
- mainspaceheatingfuel = `Electricity`: 32.32% of cell vs 17.30% of population (x1.87)
- mainspaceheatingfuel = `Mains Gas`: 61.93% of cell vs 36.37% of population (x1.70)
- mainwaterheatingfuel = `Electricity`: 33.33% of cell vs 18.29% of population (x1.82)
- mainwaterheatingfuel = `Mains Gas`: 61.03% of cell vs 36.16% of population (x1.69)
- mainwaterheatingfuel = `Missing`: 2.29% of cell vs 1.56% of population (x1.47)
- construction_period = `pre_1900`: 8.07% of cell vs 3.15% of population (x2.56)
- construction_period = `1900_1944`: 24.02% of cell vs 11.11% of population (x2.16)
- construction_period = `1945_1978`: 38.67% of cell vs 21.95% of population (x1.76)
- dwellingtypedescr = `Ground-floor apartment`: 10.55% of cell vs 4.96% of population (x2.13)
- dwellingtypedescr = `Top-floor apartment`: 11.15% of cell vs 5.28% of population (x2.11)
- dwellingtypedescr = `Mid-terrace house`: 22.82% of cell vs 13.75% of population (x1.66)

Electric-heating hypothesis: `is_electric_heating`: 32.32% of cell vs 17.30% of population (x1.87).
The hypothesis that electric heating is over-represented in this cell is CONFIRMED.
Electrically heated dwellings can have high modelled energy demand (poor fabric, direct
electric heating) while their modelled CO2 sits lower per kWh than solid-fuel stock,
pushing them above the BER threshold but below the CO2 one.

### high_co2_not_high_ber (high emissions, not high energy demand)

Most over-represented characteristics (min 1% cell share):

- mainspaceheatingfuel = `Solid Multi-Fuel`: 19.14% of cell vs 2.86% of population (x6.70)
- mainspaceheatingfuel = `Manufactured Smokeless Fuel`: 3.64% of cell vs 0.64% of population (x5.67)
- mainspaceheatingfuel = `House Coal`: 1.17% of cell vs 0.22% of population (x5.29)
- mainwaterheatingfuel = `Solid Multi-Fuel`: 18.83% of cell vs 2.62% of population (x7.20)
- mainwaterheatingfuel = `Manufactured Smokeless Fuel`: 3.50% of cell vs 0.54% of population (x6.53)
- mainwaterheatingfuel = `House Coal`: 1.18% of cell vs 0.21% of population (x5.65)
- construction_period = `1979_1993`: 27.06% of cell vs 15.70% of population (x1.72)
- construction_period = `1945_1978`: 34.78% of cell vs 21.95% of population (x1.58)
- construction_period = `1900_1944`: 12.55% of cell vs 11.11% of population (x1.13)
- dwellingtypedescr = `House`: 4.81% of cell vs 2.03% of population (x2.37)
- dwellingtypedescr = `Detached house`: 49.03% of cell vs 33.81% of population (x1.45)
- dwellingtypedescr = `Semi-detached house`: 25.77% of cell vs 26.03% of population (x0.99)

Solid-fuel check: `is_solid_fuel_heating`: 24.54% of cell vs 4.08% of population (x6.01).

## 5. Why This Justifies a Combined Score

65,700 dwellings (5.71% of the cleaned stock) are classified
high-priority by one metric but not the other. Sorting by BER alone would (a) pull in
the 32,856 high-BER-only dwellings - disproportionately electrically heated stock whose
emissions case is weaker - while (b) completely missing the 32,844 high-CO2-only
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
