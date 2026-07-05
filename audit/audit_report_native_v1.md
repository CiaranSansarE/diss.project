# Independent Audit Report — BER Dissertation Pipeline (native_v1)

Date: 2026-06-11. Scope: data integrity, split/leakage, metrics, honest-reporting screen,
and code quality for the native_v1 pipeline, per the audit brief. All checks were
recomputed from the raw/canonical/cleaned data and saved artefacts using fresh code in
`audit/01_*.py` … `audit/08_*.py` (read-only; nothing in the repo was modified).

**Auditor disclosure:** scripts 20–23 (Phase 0 fixes, outlier sensitivity, disagreement,
priority score) were authored earlier in this same working session. To avoid
self-certification, every audited figure was recomputed here with independent
implementations directly from the parquets, predictions, and logs — not by re-running or
trusting those scripts. The claims under audit derive primarily from the upstream
pipeline (scripts 12–19).

**Method note:** "VERIFIED" means independently recomputed from data/artefacts and
matching within the stated tolerance (exact for counts; 0.00005 against 4-dp-rounded
metric claims). "UNVERIFIABLE" means no artefact exists that could settle the claim
without retraining or external information.

---

## 1. Verdict table

### Data artefacts (audit/01, audit/02)

| Claim | Recomputed | Status |
|---|---|---|
| Raw txt: 1,411,418 data rows | 1,411,418 (streamed count) | VERIFIED |
| Raw txt: 211 columns, tab-delimited, utf-8-sig | 211 header fields; 0 of 1,411,418 lines with unexpected tab count | VERIFIED |
| Canonical: 1,411,418 rows × 216 cols | 1,411,418 × 216 | VERIFIED |
| Canonical = 211 originals + 5 helpers | Exactly 5 helpers (`DateOfAssessment_raw`, `DateOfAssessment_parsed`, `assessment_year`, `flag_assessment_year_invalid`, `flag_after_ber_scale_change`); all 211 originals present, original order preserved | VERIFIED |
| Originals unchanged; dates parsed correctly | 63/63 spot values identical raw-vs-canonical across 9 scattered rows × 7 columns; 9/9 date spot-parses agree with stored `assessment_year` | VERIFIED (spot-check) |
| Cleaned: 1,151,242 rows × 248 cols | 1,151,242 × 248 | VERIFIED |
| Retention 81.566340% | 81.566340% | VERIFIED |
| Each cleaning rule logged; chain sums raw→cleaned | All 10 row-filter steps independently recomputed from canonical originals match `cleaning_log_native_v1.csv` exactly (254,566 / 0 / 3,572 / 292 / 1,083 / 1 / 0 / 52 / 3 / 607); steps 11–13 remove 0 rows as logged; final 1,151,242 | VERIFIED |
| No silent extra removals | Independent replay reaches the identical final count, so no undocumented filter exists | VERIFIED |

### Cleaned-set statistics (audit/01)

| Claim | Recomputed | Status |
|---|---|---|
| mean berrating 233.8933 / median 202.3200 | 233.893335 / 202.32 | VERIFIED |
| mean co2rating 53.4915 / median 44.3500 | 53.491469 / 44.35 | VERIFIED |
| skewness 2.5480 (BER) / 3.4663 (CO2) | 2.548037 / 3.466280 (pandas bias-corrected `skew()`) | VERIFIED |
| assessment years 2009–2026 | min 2009, max 2026 | VERIFIED |
| post-scale-change 6,821 (0.592491%) | 6,821; 0.5924905% of the cleaned 1,151,242 (correct denominator) | VERIFIED |
| construction_age < 0 count 69 | 69; stored column equals `assessment_year − year_of_construction` with 0 mismatches | VERIFIED |

### Split and thresholds (audit/03)

| Claim | Recomputed | Status |
|---|---|---|
| Modelling view 1,151,173 rows | 1,151,173 | VERIFIED |
| Splits 855,030 / 108,362 / 123,994 / 63,787 | Identical; split sum equals view; 0 rows excluded or year-missing; year buckets disjoint by construction | VERIFIED |
| Thresholds 402.57 / 313.44 / 97.85 / 73.16 from TRAIN only | Train-only quantiles reproduce all four exactly (and match the persisted CSV to 1e-9). Full-view q90 = 388.13 ≠ 402.57, confirming they cannot have come from all data | VERIFIED |

### Test metrics, HGB (audit/04, audit/08) — all 28 claimed figures

All four targets: prevalence, P@10, R@10, P@20, R@20, PR-AUC, ROC-AUC each recomputed
from the saved per-row predictions with independent metric code; **all 28 figures match
the claimed table to 4 dp** (e.g. high_co2_top_10: 0.054761 / 0.359113 / 0.655817 /
0.241663 / 0.882622 / 0.563408 / 0.937888). Status: **VERIFIED**.

Supporting checks:

| Check | Result | Status |
|---|---|---|
| Identity P@k·k = R@k·positives = TP | Holds exactly for every target and both k | VERIFIED |
| @k selection = ceil(k%·n_test), deterministic | k10=12,400, k20=24,799 of the 123,994-row test set; stable mergesort descending (ties by row order); ≤10 rows tied at any cutoff | VERIFIED (doc gap, finding C-4) |
| PR-AUC implementation | sklearn `average_precision_score` (step-wise AP, not trapezoidal); ROC-AUC on continuous probabilities, not hard labels | VERIFIED |
| Stored binary targets = (rating ≥ persisted threshold) | 0 mismatches, all four targets | VERIFIED |
| Saved joblib models reproduce saved scores | Re-scored test split from the cleaned parquet through each saved HGB pipeline: max abs difference 0.00e+00 for all four targets | VERIFIED |
| Per-row scores saved? | Yes — test and 2026-holdout prediction parquets exist with row ids; headline metrics are independently verifiable without retraining | VERIFIED |

### SHAP, twins, disagreement (audit/05)

| Claim | Recomputed / inspected | Status |
|---|---|---|
| construction_period dominant, mean abs SHAP ~1.86 (BER) / ~1.81 (CO2) | 1.858655 / 1.814630 in saved tables; test sample 5,000, holdout 3,000, seed 42, TreeExplainer (check_additivity=False); two saved SHAP tables mutually consistent | VERIFIED (values), see UNVERIFIED §4 for recomputation |
| Order: …floor area, dwelling type, space-heating fuel | True for BER model. CO2 model swaps ranks 4/5 (space-heating fuel 0.5669 > dwellingtypedescr 0.3602). The repo's SHAP note reports this correctly; the claim wording is only accurate for BER | PARTIAL (wording) |
| Twin rates A 76.71 / B 40.42 / C 97.72% | 76.7102 / 40.4245 / 97.7192% — signatures rebuilt from scratch (third independent implementation) | VERIFIED |
| Recall@20 no-twin minus all-test within ±0.01 | +0.0088 (BER top-20), −0.0093 (CO2 top-20) | VERIFIED |
| Disagreement cells 888,165 / 197,377 / 32,856 / 32,844 | Exact match under percentile-rank ≥ 0.80 (average ties). Under value ≥ quantile(0.80) the cells differ by up to 83 rows — see finding C-2 | VERIFIED (definition-specific) |
| High-BER / high-CO2 marginals ~20% | 19.9987% / 19.9976% | VERIFIED |
| Notes don't conflate full-data quantiles with training thresholds | Phase 2 note states the regime distinction explicitly with both threshold sets side by side; the EDA note presents counts without conflating but also without stating the definition | VERIFIED (gap noted in C-2) |

---

## 2. Findings, by severity

### (a) Would change dissertation conclusions

**None found.** Every headline number audited reproduces from the data, the split is
clean, thresholds are train-only, encoders/imputers/scalers fit on train only, the saved
models reproduce the saved scores bit-for-bit, and the leakage and sensitivity claims
hold under independent recomputation.

### (b) Reproducibility gaps

**B-1. `requirements.txt` omits the entire modelling stack.** It pins 100+ packages
(pandas 3.0.3, numpy 2.4.6, pyarrow 24.0.0, matplotlib…) but contains **no scikit-learn,
scipy, joblib, shap, or threadpoolctl** — the packages every modelling result depends
on. The installed `.venv` has scikit-learn 1.9.0, scipy 1.17.1, shap 0.52.0; these
versions are recoverable only from the live environment, not from any committed
manifest. A fresh `pip install -r requirements.txt` cannot run scripts 09–23.

**B-2. No version control.** The repo is not a git repository, so script history cannot
be proven; "was cleaning changed after seeing results?" cannot be answered from history.
Mitigating evidence found: the 1500/500 caps appear verbatim in `03_create_clean_dataset_v1.py`
(modified 06 Jun, 15:54) and `05_…v2…py` (06 Jun) — **two days before the first model
script existed** (08–11 Jun); in the native pipeline the cleaned file and log
(11 Jun 14:39) predate the model artefacts (15:12–15:13); and the Phase 1 cap-sensitivity
analysis independently shows the caps are immaterial (recall@20 spread ≤ 0.013 across
1000/300, 1500/500, uncapped). Conclusion: no evidence of results-driven cleaning, but
only timestamps — not history — support this.

### (c) Reporting / documentation gaps

**C-1. 16,402 exact full-row duplicate records (10,211 surplus; 1.42% of the cleaned
set) are present, undisclosed, and unquantified anywhere in the notes.** (audit/06,
audit/07.) These are rows identical in **all 248 columns**. Origin is the SEAI source
itself: the raw text file contains 48,909 duplicate-line rows (30,555 surplus); the
canonical inherits them (48,910/30,556 — the off-by-one group is immaterial, see D-1);
cleaning incidentally removes about two-thirds. Because duplicates share an identical
`DateOfAssessment`, a duplicate group can never span temporal splits — so **there is no
train→test leakage from exact duplicates** — but they sit inside splits (train 13,856;
validation 1,069; test 988; holdout 489) and act as hidden sample weights in training,
metrics, prevalence, and the priority-score population. The notes repeatedly state that
*dwelling-level* deduplication is impossible (true — no address/MPRN), but exact
*record-level* duplicates are trivially detectable and were never measured. The final
review note lists "exact duplicate-dwelling removal" as a non-claim but gives no count.
Impact on conclusions: almost certainly negligible at 0.8–1.6% per split, but the
dissertation must disclose the number, and a one-line robustness check (recompute test
metrics on deduplicated rows from the saved scores — no retraining needed) would close
the question.

**C-2. The disagreement cell counts are definition-sensitive and the defining rule is
not stated where the counts first appear.** The claimed counts reproduce exactly only
under "percentile rank ≥ 0.80, average ties"; under the equally natural
"value ≥ quantile(0.80)" they differ by up to 83 rows per cell (e.g. high_both 197,420
vs 197,377). The Phase 2 note states the rank definition explicitly; the EDA note
(where the counts first appear, §11) does not. The dissertation should consistently say
"top-20% by percentile rank", not "top-20% quantile".

**C-3. SHAP ordering wording risk.** Any sentence of the form "…then water-heating
fuel, floor area, dwelling type, space-heating fuel" is correct only for the BER model;
the CO2 model ranks space-heating fuel 4th and dwelling type 5th. The repo's SHAP note
gets this right; prose derived from a one-line summary (as in the audit brief itself)
gets it wrong.

**C-4. The @k tie-breaking rule is deterministic but undocumented.** Selection uses a
stable descending mergesort, so ties at the cutoff are broken by dataset row order. With
≤10 tied rows at any cutoff out of 12,400/24,799 selected this is immaterial, but the
rule should be stated once in the methods text.

### (d) Minor

- **D-1.** Canonical exact-duplicate groups exceed raw duplicate-line groups by one
  (48,910 vs 48,909 rows in groups). Most likely cause: `encoding_errors="replace"`
  collapsing two near-identical raw lines, or a row-hash artefact. Immaterial; not
  resolved further.
- **D-2.** Legacy script 09 (xlsx pilot) wraps metric computation in
  `except Exception: return np.nan`, which could silently mask metric errors; the
  native script 17 catches `ValueError` narrowly and records model failures with
  tracebacks instead. Remaining silent handlers are NA-fallbacks in note/comparison
  formatting only — none touch audited numbers.
- **D-3.** SHAP used `check_additivity=False` (documented in the saved tables). Standard
  workaround for HGB pipelines, but it disables one internal consistency check.
- **D-4.** "Top 10%" is implemented as ceil → 12,400/123,994 = 10.0005% of test. Correct
  per the stated rule; worth one word ("at least") in the methods text.
- **D-5.** All sampling found is seeded (`random_state=42` at every `.sample()` call and
  estimator); no unseeded randomness was found in the native pipeline.

---

## 3. Examiner exposure — questions a sceptical examiner could ask

1. **"1.4% of your cleaned records are byte-identical repeats. Why are they in your
   training set, your metrics, and your priority-score population?"**
   Evidence available now: audit/06–07 counts; the proof that duplicate groups cannot
   span splits (identical dates); per-split counts. Evidence one step away: deduplicated
   re-evaluation of all test metrics from the saved per-row scores (no retraining
   required). Until that is run, the honest answer is "effect bounded by ~0.8% of test
   rows and almost certainly negligible, but not yet quantified."

2. **"Could anyone rebuild your environment and rerun this?"**
   Currently no: `requirements.txt` lacks scikit-learn/scipy/joblib/shap. The versions
   exist in `.venv` (sklearn 1.9.0, scipy 1.17.1, shap 0.52.0) and are recorded in this
   report; regenerating the manifest from the venv is a five-minute fix.

3. **"Without version control, prove your cleaning caps weren't tuned to the results."**
   Strong answer available: the caps appear in the v1 cleaning script dated two days
   before any model existed; the native cleaning outputs predate the native model
   artefacts by ~35 minutes within a linear pipeline run; and the Phase 1 sensitivity
   analysis shows results are invariant to the cap choice (Spearman ≥ 0.9967, Jaccard
   ≥ 0.951). Weakness: this rests on file timestamps, not history.

4. **"Your CO2 top-10 PR-AUC collapses from 0.56 to 0.22 after the May-2026 scale
   change. Is the model broken?"**
   Evidence available: the verified prevalence-aware decomposition (prevalence fell 33%,
   PR-AUC/prevalence fell 41%, ROC-AUC 0.9415→0.8992 on n=6,821) showing the drop is
   part mechanical, part genuine, on a quarantined subgroup never used in training. The
   defensible claim is the cautious one already in the notes.

5. **"76.71% of your test rows have an exact feature twin in training — isn't your
   recall memorisation?"**
   Evidence available: triple-verified signed deltas — no-twin test recall@20 differs
   from all-test by +0.0088/−0.0093 — plus the coarse-feature-space framing. This is
   well covered.

---

## 4. What could NOT be verified, and what would be needed

1. **SHAP values themselves.** The two saved SHAP tables are mutually consistent, the
   script is seeded, sample sizes are stated, and `shap` 0.52.0 is installed — but the
   values were not independently recomputed in this audit. Needed: a re-run of script 18
   (or an independent TreeExplainer pass on the saved models with seed 42) and a diff
   against `model_a_shap_global_importance_native_v1.csv`.
2. **Authenticity of the raw download.** No SEAI-published checksum or manifest exists in
   the repo; the file's provenance rests on its name, mtime (10 Jun 2026), and internal
   consistency. Needed: a recorded download URL, date, and SHA-256 in a provenance note.
3. **That no discarded experiments exist outside the repo.** Absence of version control
   means "what was tried and not reported" is unknowable from artefacts. The positive
   evidence is that every script's outputs are present and consistent, and the model
   comparison table shows HGB winning every validation selection metric (so no
   baseline-suppression occurred among the models that exist).
4. **Hyperparameter provenance.** HGB settings (max_iter=150, learning_rate=0.08,
   max_leaf_nodes=31) are fixed constants with no tuning artefacts. The notes do not
   claim they were tuned; whether they were informally tried against validation before
   being fixed cannot be established either way. Needed (if the dissertation wants the
   stronger claim): a sentence stating they are untuned defaults chosen a priori, or a
   small documented sweep.

---

## 5. Audit artefact index

| Script | Covers |
|---|---|
| `audit/01_data_integrity.py` | B1–B3: raw stream count, canonical schema/helpers/spot-check, cleaned stats |
| `audit/02_cleaning_chain.py` | B4: independent replay of all 10 row filters vs the cleaning log |
| `audit/03_split_thresholds.py` | C1–C3: split sizes, exclusivity, train-only thresholds |
| `audit/04_metrics_recompute.py` | D1–D4: all 28 metric figures, identity, ties, PR-AUC method |
| `audit/05_disagreement_shap_twin.py` | E5–E6 + twins: cells under two definitions, SHAP tables, twin rates and deltas |
| `audit/06_duplicates.py` | B5: exact full-row duplicates in the cleaned set |
| `audit/07_duplicates_origin.py` | B5 follow-up: duplicates in raw/canonical; split/year profile |
| `audit/08_model_scores_match.py` | D: saved models reproduce saved scores bit-for-bit |
