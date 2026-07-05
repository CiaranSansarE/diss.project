# XLSX V2 vs Native V1 Comparison Notes

## 1. Purpose

This comparison documents the impact of replacing the Excel-truncated source with the full native SEAI text source.

## 2. Main finding

`native_v1` contains 1,151,242 cleaned rows, compared with 824,395 in `xlsx_v2`, meaning `native_v1` adds 326,847 cleaned records.

## 3. Why this matters

- The old xlsx-based analysis was based on a truncated source.
- Previous EDA, Model A, and SHAP outputs are now proof-of-process only.
- Final dissertation results must use `native_v1`.

## 4. Dataset-level changes

- Row count increased from 824,395 to 1,151,242.
- Mean `berrating` changed from 229.2860 to 233.8933; median changed from 199.3200 to 202.3200.
- Mean `co2rating` changed from 52.6317 to 53.4915; median changed from 43.9100 to 44.3500.
- Assessment-year coverage remains 2009-2026 in both cleaned datasets.
- Post-scale-change records increased from 4,211 to 6,821.
- Missing main space-heating fuel records in `native_v1`: 17,915.
- Missing main water-heating fuel records in `native_v1`: 17,915.

## 5. Distribution changes

Largest assessment-year count changes:

- `2025`: native minus xlsx = 30,829; xlsx 11.301%, native 10.770%
- `2024`: native minus xlsx = 27,095; xlsx 9.860%, native 9.414%
- `2014`: native minus xlsx = 26,329; xlsx 4.664%, native 5.627%
- `2023`: native minus xlsx = 25,730; xlsx 8.308%, native 8.185%
- `2022`: native minus xlsx = 25,142; xlsx 6.281%, native 6.682%
- `2015`: native minus xlsx = 24,817; xlsx 4.284%, native 5.224%

Largest energy-rating percentage-point changes:

- `B1`: -0.526 percentage points; count difference 6,773
- `A3`: -0.444 percentage points; count difference 5,806
- `G`: 0.361 percentage points; count difference 23,578
- `B2`: -0.340 percentage points; count difference 15,463
- `A2`: -0.301 percentage points; count difference 1,877
- `C1`: 0.227 percentage points; count difference 41,305

Largest dwelling-type percentage-point changes:

- `House`: -0.674 percentage points; count difference 1,085
- `Mid-terrace house`: 0.462 percentage points; count difference 48,751
- `Mid-floor apartment`: 0.173 percentage points; count difference 20,690
- `Detached house`: -0.164 percentage points; count difference 109,172
- `Top-floor apartment`: 0.154 percentage points; count difference 18,535
- `Maisonette`: 0.125 percentage points; count difference 4,426

Largest main space-heating fuel percentage-point changes:

- `Mains Gas`: 0.663 percentage points; count difference 124,339
- `Heating Oil`: -0.488 percentage points; count difference 124,387
- `Electricity`: -0.252 percentage points; count difference 54,463
- `Manufactured Smokeless Fuel`: 0.051 percentage points; count difference 2,526
- `<MISSING>`: 0.050 percentage points; count difference 5,500
- `Bulk LPG (propane or butane)`: 0.018 percentage points; count difference 4,364

## 6. Model A readiness on native_v1

The six main Model A features exist and appear usable in `native_v1`:

- `countyname`: missing 0 (0.0000%), unique 55
- `dwellingtypedescr`: missing 0 (0.0000%), unique 11
- `construction_period`: missing 0 (0.0000%), unique 8
- `groundfloorarea_sq_m`: missing 0 (0.0000%), unique 56,687
- `mainspaceheatingfuel`: missing 17,915 (1.5561%), unique 19
- `mainwaterheatingfuel`: missing 17,915 (1.5561%), unique 18

`native_v1` has 69 records where `construction_age < 0`. As before, these should be excluded from the Model A modelling view as a conservative quality filter, while remaining documented in the cleaned dataset.

## 7. Decision

Native v1 replaces xlsx v2 as the main working dataset for final EDA, Model A, SHAP and the technical priority score.

## 8. Next step

Rerun EDA on `native_v1`, then rerun Model A and SHAP using the same narrowed dissertation scope.
