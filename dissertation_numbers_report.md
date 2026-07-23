# Dissertation Numbers Report

Generated 2026-07-16 from the native_v1 pipeline. Every value below was computed from repo artifacts/data or read directly from code. New computations were run via `src/26_fuel_excluded_sensitivity_native_v1.py` and `src/27_dissertation_numbers_checks_native_v1.py` (Section H lists exact commands). Environment: Python 3.14.0, scikit-learn 1.9.0, pandas 3.0.3.

---

## Section 0 — Pipeline handshake

All anchors recomputed from raw/cleaned artifacts (raw text file streamed line count; canonical/cleaned parquets; persisted thresholds CSV; persisted classification-metrics CSV; full-248-column duplicate hash check).

| Anchor | Expected | Recomputed | Flag |
|---|---|---|---|
| Raw native text data rows | 1,411,418 | 1,411,418 (1,411,419 lines incl. header) | MATCH |
| Raw native columns | 211 | 211 (canonical parquet = 216 cols = 211 native + 5 helpers) | MATCH |
| Final cleaned dataset | 1,151,242 | 1,151,242 | MATCH |
| Modelling view | 1,151,173 | 1,151,173 | MATCH |
| Negative-construction-age rows removed | 69 | 69 | MATCH |
| Split: train (≤2023) | 855,030 | 855,030 | MATCH |
| Split: validation (2024) | 108,362 | 108,362 | MATCH |
| Split: test (2025) | 123,994 | 123,994 | MATCH |
| Split: holdout (2026) | 63,787 | 63,787 | MATCH |
| Threshold BER top-10 | 402.57 | 402.570000 (train q90 recomputed) = persisted CSV | MATCH |
| Threshold BER top-20 | 313.44 | 313.440000 | MATCH |
| Threshold CO₂ top-10 | 97.85 | 97.850000 | MATCH |
| Threshold CO₂ top-20 | 73.16 | 73.160000 | MATCH |
| HGB test recall@20, BER top-10 | 82.05% | 0.820531 | MATCH |
| HGB test recall@20, CO₂ top-10 | 88.26% | 0.882622 | MATCH |
| HGB test recall@20, BER top-20 | 67.8% | 0.678334 | MATCH |
| HGB test recall@20, CO₂ top-20 | 74.9% | 0.748536 | MATCH |
| Exact full-row duplicates (all 248 cols) | 16,402 | 16,402 rows in duplicate groups (10,211 surplus) | MATCH |
| Post-24-May-2026 flagged records | 6,821 | 6,821 (in cleaned set and in modelling view) | MATCH |

No mismatches. Continuing.

---

## Section A — Exact cleaning rules (from `src/14_create_clean_dataset_from_native_v1.py`)

Sequential row filters (steps 1–10) then cell-sanitisation (steps 11–13). Text fields are whitespace-stripped and empty strings set to missing **before** any flag is built (lines 289–295).

- **A1. Existing ratings kept.** Field: `typeofrating` (native `TypeofRating`; raw values carry trailing whitespace, stripped first). Kept: exactly the value `Existing`. Excluded values present in the source: `Final` (214,090 rows) and `Provisional` (40,476 rows). Flag built at line 388; applied as step 1 at line 489 (removed 254,566 rows).
- **A2. Extreme high BER cap:** `berrating > 1500` kWh/m²/year removed (1,083 rows). Additionally `berrating <= 0` removed (3,572 rows, step 3) and missing removed (step 2, 0 rows).
- **A3. Extreme high CO₂ cap:** `co2rating > 500` kgCO₂/m²/year removed (1 row). Additionally `co2rating < 0` removed (292 rows, step 4).
- **A4. Floor area:** `groundfloorarea_sq_m` missing OR `<= 0` removed (0 rows, step 7); `> 1000` m² removed (52 rows, step 8). Cap of 1,000 m² CONFIRMED.
- **A5. Construction year:** "future" = `year_of_construction > 2026`, removed (3 rows, step 9). **No lower bound exists** on construction year. (Rows where construction year is after the assessment year — negative `construction_age` — are NOT removed at cleaning; the 69 such rows are excluded only at the modelling stage, script 17 lines 208–210.)
- **A6. Assessment-year validity:** valid range 2009–2026 inclusive. Invalid = assessment date missing/unparseable OR parsed year < 2009 OR > 2026 (flag lines 371–375; date masking in `valid_assessment_datetime` lines 320–332). Applied as step 10 (607 rows removed).
- **A7. U-value plausibility (set to missing, rows retained):** `uvaluewall`, `uvalueroof`, `uvaluefloor`: value `< 0` or `> 3` → missing; `uvaluewindow`: `< 0` or `> 6` → missing. 92 cells set missing in total (step 11, cleaning log).
- **A8. Efficiency bounds (set to missing, rows retained):** `hsmainsystemefficiency > 1000` → missing (1 cell); `whmainsystemeff > 1000` → missing (4 cells). Values between 100 and 1000 are retained.
- **A9. Code citations** (`src/14_create_clean_dataset_from_native_v1.py`):
  - L393: `frame["flag_ber_extreme_high"] = frame["berrating"].gt(1500).fillna(False)`
  - L394: `frame["flag_co2_extreme_high"] = frame["co2rating"].gt(500).fillna(False)`
  - L395–397: `flag_floor_area_missing` = `isna()`; `flag_floor_area_nonpositive` = `.le(0)`; `flag_floor_area_extreme_high` = `.gt(1000)`
  - L398: `frame["flag_future_construction_year"] = frame["year_of_construction"].gt(2026).fillna(False)`
  - L371–375: `flag_assessment_year_invalid = date_of_assessment.isna() | assessment_year.lt(2009) | assessment_year.gt(2026)`
  - L399–410: U-value flags, e.g. L399–401: `flag_wall_uvalue_implausible = (uvaluewall.lt(0) | uvaluewall.gt(3)).fillna(False)`; L408–410: `flag_window_uvalue_implausible = (uvaluewindow.lt(0) | uvaluewindow.gt(6)).fillna(False)`
  - L411–412: `flag_hs_eff_extreme = hsmainsystemefficiency.gt(1000)`; `flag_wh_eff_extreme = whmainsystemeff.gt(1000)`
  - Filters applied in order at L489–506; set-missing steps at L507–538.

---

## Section B — Model specification (from `src/17_rerun_model_a_native_v1.py` + saved joblib pipelines)

- **B1. Categorical encoding.**
  - Logistic regression: `OneHotEncoder(handle_unknown='ignore', sparse_output=True)`, **drop=None** (no reference category dropped) — L304–311, L326–335. Verified on the saved pipeline.
  - HGB: `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)`, `encoded_missing_value=NaN` (default) — L338–349. Verified on the saved pipeline.
  - Both models: categorical missing values are converted to an explicit string category `"Missing"` before fitting (L219–220).
- **B2. Ground-floor-area imputation:** `SimpleImputer(strategy='median')` (plus `StandardScaler` for the linear models only), embedded in the sklearn `Pipeline`/`ColumnTransformer`, so it is **fitted on the training split only** (`model.fit(x_train, y_train)`, L659). Note: cleaning step 7 removed all missing/non-positive floor areas, so the fitted imputer is a no-op on this dataset.
- **B3. Modelling-stage row handling:** 69 rows dropped for `construction_age < 0` (L208–210); a missing-target guard exists (L222–225) and removed **0** rows; split assignment would drop rows outside 2009–2026 (L237–245) — **0** rows. No other rows dropped; no listwise deletion for missing features (categoricals → "Missing", numeric → median imputer).
- **B4. Logistic regression:** solver `lbfgs` (default), L2 regularisation (default), `C=1.0` (default), `max_iter=1000`, `class_weight='balanced'`, `random_state=42` (L314–321). Saved BER top-20 model converged at `n_iter_=55`.
- **B5. HistGradientBoostingClassifier** (L358–373): non-default settings: `max_iter=150` (default 100), `learning_rate=0.08` (default 0.1), `random_state=42`. Explicitly set but equal to default: `max_leaf_nodes=31`. Key defaults in force (verified on saved models): `max_depth=None`, `min_samples_leaf=20`, `l2_regularization=0.0`, `max_bins=255`, `early_stopping='auto'` → **early stopping ACTIVE** (n > 10,000; `validation_fraction=0.1`, `n_iter_no_change=10`, `scoring='loss'`, `tol=1e-07`). Fitted state of all four saved classifiers: `n_iter_ = 150` — early stopping never triggered; all models ran the full 150 iterations.
- **B6.** Class weighting: only logistic regression (`class_weight='balanced'`); HGB `class_weight=None`. Probability calibration: **none anywhere**. Hyperparameter tuning: **none** — HGB settings are fixed constants in code with no search artifacts; the only selection performed is *model-type* selection (dummy vs LR vs HGB) by **validation PR-AUC** (`create_model_comparison_summary`, L795–860), with test metrics reported for the selected model only.
- **B7. Seeds:** `random_state=42` throughout — LR (L319), HGB classifier (L368) and regressor (L392), the cleaning-stage 50,000-row sample CSV (script 14, L45/L936), SHAP background/explanation samples and permutation importance (scripts 18/10, `RANDOM_STATE=42`), outlier-sensitivity retrains (script 21 reuses script 17 specs), and the new scripts 26/27.
- **B8. Versions** (live venv, verified by import): Python 3.14.0; pandas 3.0.3; numpy 2.4.6; scikit-learn 1.9.0; scipy 1.17.1; shap 0.52.0; joblib 1.5.3; pyarrow 24.0.0; matplotlib 3.10.9; threadpoolctl 3.6.0. `requirements.txt` was regenerated from the venv (`pip freeze`, 121 pinned packages, UTF-8) because the previous file omitted the entire modelling stack (see Section H).
- **B9. Dummy baselines:** `DummyClassifier(strategy='prior')` (L355); secondary regression task used `DummyRegressor(strategy='median')` (L380).

---

## Section C — Robustness numbers

### C1. Feature-twin check (persisted artifact: `duplicate_feature_twin_model_performance_native_v1.csv`)
- Metric: **recall@20** (top 20% of each cohort ranked by the saved six-feature HGB probability; PR-AUC and precision@20 also persisted). Targets covered by the persisted artifact: **the two top-20 targets only**.
- 2025 test values (recall@20):
  - `high_ber_top_20_percent`: all test rows **0.6783**; with-training-set-twin cohort 0.6729; **without-twin cohort 0.6871** (n=28,878)
  - `high_co2_top_20_percent`: all test rows **0.7485**; with-twin 0.7522; **without-twin 0.7392** (n=28,878)
- The expected pair "BER 0.6871 vs 0.6783" is **without-twin vs all-test** (not with-twin, which is 0.6729); "CO₂ 0.7392 vs 0.7485" likewise is without-twin vs all-test. CONFIRMED.

### C2. Recall@20 with/without cross-split feature twins — all four targets (NEW, `feature_twin_recheck_all_targets_native_v1.csv`; signature logic replicated from script 19 and cross-checked exactly against the persisted top-20 rows before use)

| Target | All test (n=123,994) | With twin (n=95,116) | Without twin (n=28,878) |
|---|---|---|---|
| high_ber_top_10_percent | 0.8205 | 0.8204 | 0.7995 |
| high_ber_top_20_percent | 0.6783 | 0.6729 | 0.6871 |
| high_co2_top_10_percent | 0.8826 | 0.9017 | 0.8413 |
| high_co2_top_20_percent | 0.7485 | 0.7522 | 0.7392 |

Cohort prevalences differ (e.g. BER top-10: 5.54% with-twin vs 10.30% without-twin).

### C3. Test rows sharing an exact six-feature signature with any training record
**76.7102%** (main_model_signature = county | dwelling type | construction period | floor area rounded to integer m² | space fuel | water fuel). Recomputed from scratch in script 27 and equal to the persisted `duplicate_feature_twin_summary_native_v1.csv` value (76.7102%).

### C4. Outlier-cap sensitivity (persisted artifact: `outlier_sensitivity_metrics_native_v1.csv`; tight/loose retrained with the identical pipeline, current recomputed from saved predictions)
Configurations tested: **tight** = BER cap 1000 / CO₂ cap 300; **current** = 1500 / 500 (baseline); **loose** = no upper caps (non-positive BER and negative CO₂ rules retained).

2025 test **PR-AUC**:

| Target | tight | current | loose |
|---|---|---|---|
| high_ber_top_10 | 0.4730 | 0.5144 | 0.5261 |
| high_ber_top_20 | 0.5643 | 0.5828 | 0.5893 |
| high_co2_top_10 | 0.5241 | 0.5634 | 0.5748 |
| high_co2_top_20 | 0.6029 | 0.6180 | 0.6233 |

2025 test **recall@20**:

| Target | tight | current | loose |
|---|---|---|---|
| high_ber_top_10 | 0.8071 | 0.8205 | 0.8240 |
| high_ber_top_20 | **0.6685** | 0.6783 | **0.6815** |
| high_co2_top_10 | 0.8763 | 0.8826 | 0.8841 |
| high_co2_top_20 | **0.7453** | 0.7485 | **0.7507** |

**Flag:** the expected ranges in the brief (0.6685–0.6815 and 0.7453–0.7507) are the **recall@20** ranges for BER top-20 and CO₂ top-20 across the three cap variants — they are not PR-AUC values. Actual PR-AUC ranges: BER top-20 0.5643–0.5893; CO₂ top-20 0.6029–0.6233. Test-set sizes differ slightly by variant (123,595 / 123,994 / 124,099) because the caps change which 2025 rows exist.

### C5. Caps-disabled re-run (steps 5–6 off)
Already computed: the **loose** variant of script 21 is exactly this configuration (BER>1500 and CO₂>500 caps disabled; BER≤0 and CO₂<0 rules retained), retrained end-to-end. Test results vs capped baseline:
- high_ber_top_20: PR-AUC 0.5893 vs 0.5828 (+0.0065); recall@20 0.6815 vs 0.6783 (+0.0032)
- high_co2_top_20: PR-AUC 0.6233 vs 0.6180 (+0.0053); recall@20 0.7507 vs 0.7485 (+0.0022)
- (top-10 targets: PR-AUC +0.0117 / +0.0114; recall@20 +0.0035 / +0.0015)

### C6. 2026 sensitivity holdout, pre vs post scale change (persisted artifact: `holdout_2026_prevalence_aware_metrics_native_v1.csv`)

| Target | Cohort | n | Prevalence | PR-AUC | Recall@20 |
|---|---|---|---|---|---|
| high_ber_top_10 | pre (or unflagged) | 56,966 | 0.0595 | 0.5054 | 0.8455 |
| high_ber_top_10 | post | 6,821 | 0.0475 | 0.2997 | 0.8364 |
| high_ber_top_20 | pre | 56,966 | 0.1241 | 0.5768 | 0.6999 |
| high_ber_top_20 | post | 6,821 | 0.1037 | 0.4755 | 0.7313 |
| high_co2_top_10 | pre | 56,966 | 0.0483 | 0.5586 | 0.9027 |
| high_co2_top_10 | post | 6,821 | 0.0325 | 0.2226 | 0.7928 |
| high_co2_top_20 | pre | 56,966 | 0.1075 | **0.6236** | 0.7759 |
| high_co2_top_20 | post | 6,821 | 0.0699 | **0.3820** | 0.7673 |

Expected CO₂ top-20 ≈ 0.6236 pre vs ≈ 0.3820 post: CONFIRMED.

### C7. Permutation importance (persisted artifact: `model_a_permutation_importance_native_v1.csv`)
Sample: 10,000 rows from the 2025 test set (seed 42); scoring: `average_precision`; `n_repeats=5`; computed on the saved six-feature HGB pipelines.

- BER top-20 permutation order: construction_period (0.2521) > mainspaceheatingfuel (0.1238) > groundfloorarea_sq_m (0.1205) > dwellingtypedescr (0.0732) > mainwaterheatingfuel (0.0302) > countyname (0.0067)
- CO₂ top-20 permutation order: mainspaceheatingfuel (0.2178) > construction_period (0.2168) > dwellingtypedescr (0.0722) > groundfloorarea_sq_m (0.0658) > mainwaterheatingfuel (0.0332) > countyname (0.0048)
- SHAP (grouped mean |SHAP|, test_2025) BER top-20: construction_period (1.8587) > mainwaterheatingfuel (0.8092) > groundfloorarea (0.3896) > dwellingtypedescr (0.3828) > mainspaceheatingfuel (0.3207) > countyname (0.0906)
- SHAP CO₂ top-20: construction_period (1.8146) > mainwaterheatingfuel (0.7534) > groundfloorarea (0.6810) > mainspaceheatingfuel (0.5669) > dwellingtypedescr (0.3602) > countyname (0.0823)
- Agreement: the orderings **do not fully agree**. Construction period is rank 1 in SHAP for both targets and rank 1 (BER) / rank 2 (CO₂) in permutation; countyname is rank 6 in all four orderings. The two fuel features swap sharply: main water-heating fuel is rank 2 under SHAP but rank 5 under permutation for both targets, while main space-heating fuel is rank 5/4 under SHAP but rank 2/1 under permutation — consistent with credit-splitting between two highly related features.

---

## Section D — NEW RUN: fuel-excluded sensitivity model
Script: `src/26_fuel_excluded_sensitivity_native_v1.py`. Identical modelling view (1,151,173; sanity-checked), identical temporal split (sanity-checked), persisted thresholds re-applied (train positives sanity-checked: 85,506 / 171,023 / 85,511 / 171,061), identical HGB constructor (`max_iter=150, learning_rate=0.08, max_leaf_nodes=31, random_state=42`; all four four-feature fits also ran the full 150 iterations). Four features: county, dwelling type, construction period, ground-floor area. Outputs: `outputs/tables/fuel_excluded_model_a_test_metrics_native_v1.csv`, `outputs/tables/fuel_excluded_shap_co2_top20_native_v1.csv`.

### D1. PR-AUC, 2025 test

| Target | Six-feature | Four-feature | Delta |
|---|---|---|---|
| high_ber_top_10 (control) | 0.5144 | 0.4260 | −0.0884 |
| high_ber_top_20 (control) | 0.5828 | 0.5282 | −0.0547 |
| high_co2_top_10 | 0.5634 | 0.3550 | −0.2084 |
| high_co2_top_20 | 0.6180 | 0.4856 | −0.1324 |

### D2. Recall@20 and precision@20, 2025 test

| Target | R@20 six | R@20 four | ΔR@20 | P@20 six | P@20 four | ΔP@20 |
|---|---|---|---|---|---|---|
| high_ber_top_10 (control) | 0.8205 | 0.7909 | −0.0296 | 0.2727 | 0.2628 | −0.0098 |
| high_ber_top_20 (control) | 0.6783 | 0.6601 | −0.0182 | 0.4517 | 0.4396 | −0.0121 |
| high_co2_top_10 | 0.8826 | 0.7872 | −0.0954 | 0.2417 | 0.2155 | −0.0261 |
| high_co2_top_20 | 0.7485 | 0.6708 | −0.0777 | 0.4380 | 0.3925 | −0.0455 |

(ROC-AUC for reference: CO₂ top-20 0.9128 → 0.8800; CO₂ top-10 0.9379 → 0.8995; BER top-20 0.8973 → 0.8873; BER top-10 0.9223 → 0.9083.)

### D3. Grouped SHAP, four-feature CO₂ top-20 model (5,000-row 2025 test sample, 1,000-row train background, seed 42, TreeExplainer with check_additivity=False)

| Feature | mean abs SHAP | Rank (four-feature) | Six-feature CO₂ top-20 comparison |
|---|---|---|---|
| construction_period | 1.4202 | 1 | was 1.8146, rank 1 |
| groundfloorarea_sq_m | 0.9177 | 2 | was 0.6810, rank 3 |
| countyname | 0.4162 | 3 | was 0.0823, rank 6 |
| dwellingtypedescr | 0.3953 | 4 | was 0.3602, rank 5 |

The largest relative gain is **countyname** (×5.1 mean |SHAP|, rank 6 → 3); groundfloorarea also rises (×1.35). County absorbs the largest share of the removed fuel signal, with floor area second.

---

## Section E — NEW RUN: county composition crosstab (for §6.6)
Script: `src/27_dissertation_numbers_checks_native_v1.py` (from the scored priority parquet, script-24 county mapping replicated; per-county totals, P1 counts and pre-1978 shares cross-checked exactly against `county_priority_summary_native_v1.csv`). Output: `outputs/tables/county_p1_composition_check_native_v1.csv`. "Pre-1978" = construction_period ∈ {pre_1900, 1900_1944, 1945_1978}. "Oil or solid" = union of the script-24 regex definitions on main space-heating fuel.

### E1. % of assessed records built pre-1978 (all assessed records in scope)

| Scope | Pre-1978 share (all assessed) | Pre-1978 share (P1 records only) |
|---|---|---|
| NATIONAL | 36.22% | 75.79% |
| Offaly | 34.59% | 66.24% |
| Leitrim | 29.66% | 70.64% |
| Roscommon | 32.91% | 77.50% |
| Tipperary | 41.49% | 77.51% |
| Mayo | 33.70% | 73.17% |

### E2. % with oil or solid-fuel main space heating

| Scope | Oil share | Solid share | Oil-or-solid (all assessed) | Oil-or-solid (P1 only) |
|---|---|---|---|---|
| NATIONAL | 39.29% | 4.08% | 43.37% | 60.07% |
| Offaly | 55.10% | 17.41% | 72.52% | 87.92% |
| Leitrim | 67.47% | 8.72% | 76.18% | 83.14% |
| Roscommon | 70.51% | 7.69% | 78.20% | 83.93% |
| Tipperary | 62.70% | 7.55% | 70.24% | 79.09% |
| Mayo | 71.69% | 6.77% | 78.46% | 80.96% |

### E3. % of county's assessed records in P1 (national = 20.00%)

| County | Assessed records | P1 records | P1 share |
|---|---|---|---|
| Offaly | 16,665 | 4,944 | 29.67% |
| Leitrim | 9,590 | 2,698 | 28.13% |
| Roscommon | 15,632 | 4,382 | 28.03% |
| Tipperary | 39,053 | 10,792 | 27.63% |
| Mayo | 33,584 | 9,000 | 26.80% |

### E4. Urban/rural indicator
**UNAVAILABLE** — no column matching urban/rural/settlement/town exists in the cleaned dataset schema (all 248 column names checked). Not proxied, per the brief.

---

## Section F — NEW RUN: ranking comparison (combined vs single-metric top-20% sets)
Script: `src/27_dissertation_numbers_checks_native_v1.py`. Outputs: `outputs/tables/ranking_comparison_combined_vs_single_native_v1.csv`, `outputs/tables/ranking_comparison_newly_captured_profile_native_v1.csv`. Sets: combined P1 = `priority_band == "P1"` (n=230,249); BER-only = `r_ber ≥ 0.80` (n=230,233); CO₂-only = `r_co2 ≥ 0.80` (n=230,221).

### F1. Jaccard overlaps
- Combined P1 vs BER-only top-20%: **0.856902** (intersection 212,498). This IS the existing 0.8569 figure — it belongs to **combined P1 vs top-20% by BER percentile rank (r_ber ≥ 0.80)**; recomputed value equals the persisted sensitivity CSV to 1e-9.
- Combined P1 vs CO₂-only top-20%: **0.876345** (intersection 215,062). (New computation.)
- BER-only vs CO₂-only: **0.750263** (intersection 197,377 — identical to the `high_both` disagreement cell). (New computation.)

### F2. Records in combined P1 but NOT in BER-only top-20%
**17,751** (matches the persisted priority-score note).

### F3. Profile: newly captured group vs all of P1

| Statistic | Combined-P1 not in BER-only (n=17,751) | All P1 (n=230,249) |
|---|---|---|
| Top fuel 1 | Heating Oil — 69.81% | Heating Oil — 43.11% |
| Top fuel 2 | Solid Multi-Fuel — 19.58% | Electricity — 21.04% |
| Top fuel 3 | Manufactured Smokeless Fuel — 4.20% | Mains Gas — 17.19% |
| Top period 1 | 1945_1978 — 35.77% | 1945_1978 — 36.46% |
| Top period 2 | 1979_1993 — 26.77% | 1900_1944 — 30.07% |
| Top period 3 | 1994_2005 — 18.71% | 1979_1993 — 12.64% |
| Median BER rating | 292.97 | 386.92 |
| Median CO₂ rating | 74.85 | 92.79 |

### F4. One-line answer supported by the data
The combined score adds oil- and solid-fuel-heated dwellings (93.6% of the newly captured group) whose modelled energy demand sits just below the BER-only top-20% boundary (median BER 292.97 vs the 299.41 cut) but whose modelled emissions are above the CO₂ top-20% boundary (median CO₂ 74.85 vs the 69.48 cut), concentrated in 1945–2005 stock — records a BER-only ranking misses.

---

## Section G — Priority-score sensitivity

### G1. P1 churn under alternative weightings (recomputed from the scored parquet; every Jaccard equals the persisted `priority_score_sensitivity_native_v1.csv` value to 1e-9; output: `outputs/tables/priority_weight_churn_counts_native_v1.csv`)

| Weighting (BER/CO₂) | P1 size | Enter P1 | Leave P1 | Jaccard vs baseline 50/50 |
|---|---|---|---|---|
| 30/70 | 230,249 | 6,302 | 6,302 | 0.946718 |
| 40/60 | 230,249 | 3,166 | 3,166 | 0.972872 |
| 60/40 | 230,249 | 3,268 | 3,268 | 0.972011 |
| 70/30 | 230,249 | 6,699 | 6,699 | 0.943456 |

(Enter = leave in each row because the P1 band size is 230,249 under every weighting.)

### G2. Tie handling and rank/value correspondence
- Tie method CONFIRMED: re-ranking `berrating`/`co2rating` with `rank(pct=True, method="average")` reproduces the stored `r_ber`/`r_co2` with max abs difference **0.00e+00** (code: `src/23_priority_score_native_v1.py` L91–93).
- Full-dataset value quantiles: berrating q80 = **299.40** kWh/m²/year; co2rating q80 = **69.47** kgCO₂/m²/year (so "≈299.4 and ≈69.5" is confirmed).
- Exact boundary of the rank-based top-20% sets: minimum berrating inside the `r_ber ≥ 0.80` set = **299.41** and maximum outside = 299.40 (i.e. the rank cut selects berrating ≥ 299.41; records tied at exactly 299.40 fall outside under average ties). CO₂: minimum inside = **69.48**, maximum outside = 69.47. Set sizes: 230,233 (BER) and 230,221 (CO₂).

---

## Section H — Verification block

**Deviations from Section 0 anchors:** none. All 20 anchors MATCH.

**Judgement calls made:**
1. **C4:** the brief's "expected PR-AUC ranges" (0.6685–0.6815; 0.7453–0.7507) are actually the **recall@20** ranges for BER top-20 and CO₂ top-20 across cap variants. Both metrics are reported; the actual PR-AUC ranges are 0.5643–0.5893 and 0.6029–0.6233.
2. **C1:** the brief's "with twins included" figure (0.6783 / 0.7485) is the **all-test-rows** value, not the with-twin cohort (0.6729 / 0.7522). All three cohorts are reported.
3. **C5:** answered from the existing loose-variant retrain (script 21), which is exactly "steps 5–6 disabled"; no fresh retrain was needed. Note the loose test set has 124,099 rows (105 uncapped 2025 rows re-enter).
4. **E:** "pre-1978" implemented as construction_period ∈ {pre_1900, 1900_1944, 1945_1978} (the nearest boundary the period bins support, bins from script 14 L545–549); "oil or solid" is the union of script 24's regex definitions (L319–320), computed directly rather than summing the two persisted shares.
5. **E honest-reporting flag for §6.6:** on the all-assessed-records basis, pre-1978 shares in Offaly (34.59%), Leitrim (29.66%), Roscommon (32.91%) and Mayo (33.70%) are **at or below** the national 36.22%; only Tipperary (41.49%) is above. The five counties' high P1 shares are driven overwhelmingly by fuel mix (oil-or-solid 70.2–78.5% vs national 43.4%), not by an older assessed stock. Any §6.6 sentence attributing their P1 concentration to "older stock" is not supported by these numbers; "higher-carbon heating fuels" is strongly supported.
6. **D3 SHAP:** shap's TreeExplainer masker subsampled the 1,000-row background to its default `max_samples=100` (library message recorded); `check_additivity=False` was used after the additivity check tripped, matching the main pipeline's documented behaviour.
7. **Duplicates definition:** 16,402 = rows belonging to an exact full-row duplicate group across all 248 cleaned columns (hash screen then exact confirmation); 10,211 = surplus rows beyond the first of each group.
8. **B8:** `requirements.txt` was **regenerated** from the live venv (`python -m pip freeze`, UTF-8, 121 packages). The previous file was UTF-16 and omitted scikit-learn, scipy, shap, joblib and threadpoolctl entirely, so it could not reproduce the modelling environment.
9. **C2:** extends the persisted twin analysis to all four targets; before use, the recomputed signature logic was cross-checked against the persisted artifacts (test twin rate equal to 4 dp; both persisted top-20 recall values equal to 1e-9).

**Exact commands run for the new computations (Sections C2, D, E, F, G1, G2):**

```
.venv\Scripts\python.exe src\26_fuel_excluded_sensitivity_native_v1.py
.venv\Scripts\python.exe src\27_dissertation_numbers_checks_native_v1.py
.venv\Scripts\python.exe -m pip freeze | Out-File -FilePath requirements.txt -Encoding utf8
```

New artifacts written (none overwrite existing outputs):
- `outputs/tables/fuel_excluded_model_a_test_metrics_native_v1.csv` (D1/D2)
- `outputs/tables/fuel_excluded_shap_co2_top20_native_v1.csv` (D3)
- `outputs/tables/feature_twin_recheck_all_targets_native_v1.csv` (C2)
- `outputs/tables/county_p1_composition_check_native_v1.csv` (E)
- `outputs/tables/ranking_comparison_combined_vs_single_native_v1.csv` (F1)
- `outputs/tables/ranking_comparison_newly_captured_profile_native_v1.csv` (F3)
- `outputs/tables/priority_weight_churn_counts_native_v1.csv` (G1)
