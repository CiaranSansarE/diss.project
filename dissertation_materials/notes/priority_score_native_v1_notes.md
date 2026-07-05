# Technical Priority Score Native V1 Notes

## 1. Purpose and Scope

A transparent, auditable technical priority score over the full cleaned native_v1
dataset (1,151,242 rows), built from OBSERVED cleaned `berrating` and `co2rating`
(not Model A predictions). Script: `src/23_priority_score_native_v1.py`. Scored output:
`data/processed/ber_priority_score_native_v1.parquet`.

## 2. Score Definition (exact)

- `r_ber` = percentile rank of `berrating` over the full cleaned dataset, in (0, 1].
- `r_co2` = percentile rank of `co2rating` over the full cleaned dataset, in (0, 1].
- `priority_score = w * r_ber + (1 - w) * r_co2`, baseline `w = 0.5`.
- Ties: pandas average-rank method (`rank(pct=True, method="average")`) - tied raw
  values receive the mean of the ranks they span, so identical ratings always receive
  identical scores.
- `priority_band`: quintiles of `priority_score` via `pd.qcut`, labelled P1 (top 20%,
  highest priority) to P5 (bottom 20%).
- This is the same percentile-rank machinery as the Phase 2 disagreement analysis; the
  rank thresholds were verified to reproduce the Phase 2 cell counts exactly.

## 3. Band Edges and Counts

Exact band edges (priority_score scale; full table:
`outputs/tables/priority_score_band_edges_native_v1.csv`):

- `P5`: (0.000002, 0.209437]
- `P4`: (0.209437, 0.400301]
- `P3`: (0.400301, 0.593999]
- `P2`: (0.593999, 0.795834]
- `P1`: (0.795834, 1.000000]

Band counts and rating summaries
(`outputs/tables/priority_score_band_counts_native_v1.csv`):

- `P1`: 230,249 rows (20.00%), mean BER 443.1, mean CO2 109.70
- `P2`: 230,248 rows (20.00%), mean BER 258.1, mean CO2 58.46
- `P3`: 230,246 rows (20.00%), mean BER 203.4, mean CO2 44.36
- `P4`: 230,250 rows (20.00%), mean BER 163.2, mean CO2 34.33
- `P5`: 230,249 rows (20.00%), mean BER 101.7, mean CO2 20.61

Band composition by construction period, space/water heating fuel, dwelling type and
county, with over-representation ratios:
`outputs/tables/priority_score_band_profiles_native_v1.csv`.

## 4. Sensitivity Suite

Full table: `outputs/tables/priority_score_sensitivity_native_v1.csv`.

Weight perturbation (w in {0.3, 0.4, 0.5, 0.6, 0.7}):

- w=0.3_vs_baseline_w=0.5: Spearman 0.9974, P1 Jaccard 0.9467
- w=0.4_vs_baseline_w=0.5: Spearman 0.9993, P1 Jaccard 0.9729
- w=0.5_vs_baseline_w=0.5: Spearman 1.0000, P1 Jaccard 1.0000
- w=0.6_vs_baseline_w=0.5: Spearman 0.9994, P1 Jaccard 0.9720
- w=0.7_vs_baseline_w=0.5: Spearman 0.9974, P1 Jaccard 0.9435

Score basis: min-max-normalised raw values vs percentile ranks (both w=0.5):
Spearman 0.9992, P1 Jaccard 0.9680. Percentile ranks are kept as the
primary basis because min-max is dominated by the extreme right tail of the raw
ratings, while ranks are invariant to monotone rescaling.

Outlier-cap interaction (score rebuilt within each Phase 1 cleaning variant):

- tight_vs_current: P1 Jaccard 0.9600
- current_vs_loose: P1 Jaccard 0.9916
- tight_vs_loose: P1 Jaccard 0.9520

The current-variant P1 was verified to equal the main scored P1 exactly before
comparing across variants.

BER-only comparison: selecting the top 20% by `berrating` alone vs the combined-score
P1 gives Jaccard 0.8569. 17,751 dwellings enter P1 that a BER-only
sort would exclude, and 17,735 BER-only selections drop out of P1. This is the
quantified link to the Phase 2 disagreement analysis: the combined score systematically
brings in high-CO2 (solid-fuel/oil) stock and demotes part of the high-BER-only
(electric/gas) stock.

## 5. Stability Summary

The ranking is highly stable: the lowest P1 Jaccard across the weight grid is
0.9435, and across outlier-cap variants 0.9520. The substantive choice is the
BER/CO2 weight w, which is an explicit, tunable policy lever rather than a hidden
modelling decision.

## 6. What This Score Does NOT Claim

- No measured energy use: both inputs are modelled assessment outputs (BER/CO2 ratings).
- No cost-effectiveness: the score says nothing about retrofit cost, feasibility, or
  abatement cost per tonne.
- No equity or income weighting: fuel poverty, tenure, and household income are out of
  scope by design; the score is technical only.
- No dwelling identity: records are assessments in the cleaned dataset; repeated
  assessments of one dwelling cannot be deduplicated in the public data.
- No out-of-time claim: the score is a descriptive ranking of the cleaned stock as
  assessed, distinct from Model A's temporal screening evaluation.
