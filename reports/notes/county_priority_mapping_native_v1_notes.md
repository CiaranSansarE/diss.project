# County Priority Mapping Native V1 Notes

## 1. Purpose

This is a descriptive county-level extension of the final native_v1 BER/CO2 technical priority score. It summarises where high-priority assessed BER records are concentrated. It is not a new modelling branch, not a policy allocation engine, and not evidence of measured household energy use, retrofit savings, cost-effectiveness, equity targeting, or causal effects.

## 2. Dataset used

- Scored dataset: `data/processed/ber_priority_score_native_v1.parquet`
- Row count: 1,151,242
- Priority score basis: observed cleaned `berrating` and `co2rating` percentile ranks, combined with equal baseline weight.
- P1 definition: highest-priority quintile of the final technical priority score.

## 3. County-name handling

The original SEAI `countyname` field was preserved as `countyname_original`. Dublin postal districts such as `Dublin 1`, `Dublin 7`, and `Dublin 24` were aggregated to `Dublin` for `county_for_national_map`, while the original postal detail was retained in `county_or_postal_district` and in the Dublin postal-district table. `Co.` prefixes were removed from county names. City values such as Cork City, Galway City, Limerick City, and Waterford City were aggregated to their county names for national county-level mapping.

No unmapped or unusual county values were found after deterministic cleaning.

Dublin postal districts were present and summarised separately (25 districts).

## 4. Main county findings

Top counties by P1 assessed BER record count:

- Dublin: 53,959, 327,947 records
- Cork: 25,924, 131,330 records
- Galway: 13,480, 64,435 records
- Tipperary: 10,792, 39,053 records
- Limerick: 10,370, 51,211 records

Top counties by P1 share, among counties with at least 2,000 assessed records:

- Offaly: 29.67%, 16,665 records
- Leitrim: 28.13%, 9,590 records
- Roscommon: 28.03%, 15,632 records
- Tipperary: 27.63%, 39,053 records
- Mayo: 26.80%, 33,584 records

Top counties by mean priority score:

- Mayo: 0.5749, 33,584 records
- Roscommon: 0.5640, 15,632 records
- Leitrim: 0.5624, 9,590 records
- Donegal: 0.5603, 38,179 records
- Tipperary: 0.5581, 39,053 records

These rankings need not identify the same counties. P1 count is influenced by the number of assessed records, while P1 share and mean priority score describe the composition of assessed BER records in each county.

## 5. Fuel and age decomposition

Among the highest P1-share counties, the average share of pre-1978 assessed records is 34.47%. Within P1 records in those counties, average fuel shares are heating oil 53.88%, solid fuel 29.12%, electricity 14.90%, and mains gas 0.93%. These figures describe assessed BER record mix, not causal drivers.

The county table also reports shares for pre-1900, 1900-1944, 1945-1978, pre-1945, pre-1978, heating oil, solid fuel, electricity, and mains gas. These should be read as descriptive stock-mix indicators for assessed records.

## 6. BER-vs-CO2 spatial disagreement

The BER-vs-CO2 categories use full-dataset percentile ranks:

- `high_ber = r_ber >= 0.80`
- `high_co2 = r_co2 >= 0.80`

Top counties by high-CO2-not-high-BER share:

- Wexford: 5.44%, 39,312 records
- Kerry: 5.40%, 38,160 records
- Clare: 5.17%, 29,839 records
- Mayo: 4.99%, 33,584 records
- Donegal: 4.90%, 38,179 records

Top counties by high-BER-not-high-CO2 share:

- Dublin: 5.78%, 327,947 records
- Cork: 3.05%, 131,330 records
- Waterford: 2.68%, 31,698 records
- Wicklow: 2.54%, 33,102 records
- Limerick: 2.09%, 51,211 records

This disagreement analysis supports using a combined BER/CO2 technical score rather than relying on BER alone.

## 7. Map-ready output

Map-ready CSV created: `outputs/tables/county_priority_map_ready_native_v1.csv`

Map status: No boundary file found under data/external, data/raw, data/spatial, or data/gis.

If no map file was created, the map-ready CSV can be joined to an official Irish county boundary file in QGIS, Tableau, Power BI, or Python.

## 8. Interpretation caution

- These are assessed BER records, not exact homes.
- The public BER data do not include addresses or MPRNs.
- BER records are not a complete random sample of all Irish dwellings.
- County patterns are descriptive and may reflect dwelling mix, heating fuel, age, floor area, assessment timing, and sample composition.
- Results should not be interpreted as final policy allocation.

## 9. Dissertation use

Recommended main-text use: one table or figure showing top counties by P1 share, or a P1-share map if an official boundary file is joined.

Recommended appendix use: full county summary table, map-ready CSV, BER-vs-CO2 disagreement county table, and Dublin postal-district table.
