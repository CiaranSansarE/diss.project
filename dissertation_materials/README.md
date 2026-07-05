# Dissertation Materials — BER Retrofit Prioritisation (native_v1)

Everything needed to write the dissertation, compiled 2026-06-11. **These are COPIES** —
the canonical originals remain at `reports/notes/`, `outputs/tables/`, `outputs/figures/`,
and `audit/` in the repo, and every number remains traceable to a numbered script in
`src/`. If anything is re-run, re-copy from the originals.

Not included (too large; still in the repo): the parquets in `data/` — including the
scored dataset `data/processed/ber_priority_score_native_v1.parquet` — and the model
artefacts in `outputs/models/`.

## Folder map

| Folder | Contents |
|---|---|
| `notes/` | All 37 markdown analysis notes, including the legacy v1/v2 (xlsx pilot) notes that document the truncation discovery and rebuild decision |
| `tables/` | All 74 `*_native_v1` CSV tables — every number cited in the notes |
| `figures/` | All 28 `*_native_v1` PNG figures (EDA, Model A, SHAP) |
| `audit/` | Independent audit report + the 8 verification scripts behind it |

## Start here

1. **`notes/results_summary_native_v1.md`** — consolidated Phase 0–3 results; every key
   table referenced by path; the "claims this supports / does not support" section.
2. **`audit/audit_report_native_v1.md`** — independent verification of every headline
   figure (all verified; no conclusion-changing findings), the findings to address in
   the limitations chapter, and the five questions an examiner is most likely to ask.
3. **`notes/final_analysis_review_native_v1.md`** and
   **`notes/project_review_before_outlier_and_priority_score_native_v1.md`** — overall
   narrative and project state reviews.

## Chapter-by-chapter pointers

### Data chapter (source, integrity, cleaning)

- `notes/native_raw_audit_v1_notes.md`, `notes/critical_dataset_integrity_review_and_rebuild_plan.md`
  — why the xlsx source was abandoned (Excel row-limit truncation).
- `notes/native_canonical_extract_v1_notes.md`, `notes/cleaning_native_v1_notes.md`
  — canonical build and the 13 cleaning rules.
- `tables/cleaning_log_native_v1.csv`, `tables/cleaning_rationale_native_v1.csv`
  — per-rule removal counts (audit-verified to sum raw → cleaned exactly).
- `tables/recovered_rows_year_distribution_native_v1.csv` + `notes/phase0_reporting_fixes_native_v1_notes.md` §2
  — which years the truncation removed (NOT a chronological cut — key data-chapter point).
- Limitations input: audit finding C-1 — 16,402 exact full-row duplicate records (1.42%,
  inherited from the SEAI source, within-split only) must be disclosed.

### EDA chapter

- `notes/eda_native_v1_notes.md` + all `figures/eda_*.png` + `tables/eda_*_native_v1.csv`.

### Methodology chapter (Model A)

- `notes/model_a_screening_native_v1_notes.md` — features, temporal split
  (855,030 / 108,362 / 123,994 / 63,787), train-only thresholds
  (402.57 / 313.44 / 97.85 / 73.16), model specs, selection by validation PR-AUC.
- `tables/model_a_train_thresholds_native_v1.csv`, `tables/model_a_split_counts_native_v1.csv`,
  `tables/lr_encoding_audit_native_v1.csv` (LR is one-hot → fair linear benchmark).
- Methods wording from the audit: state the @k tie rule (stable sort, ceil selection)
  and say "top-20% by percentile rank" (not "quantile") for the disagreement analysis.

### Results chapter

- Headline test metrics: `tables/model_a_screening_metrics_native_v1.csv`,
  `tables/model_a_classification_metrics_native_v1.csv`,
  `tables/model_a_model_comparison_summary_native_v1.csv`;
  figures `figures/model_a_test_precision_recall_comparison_native_v1.png` etc.
  (all 28 headline figures independently audit-verified to 4 dp).
- SHAP: `notes/model_a_shap_native_v1_notes.md`, `tables/model_a_shap_*.csv`,
  `figures/model_a_shap_bar_*.png`. NB: CO2 model ranks space-heating fuel 4th and
  dwelling type 5th — do not reuse the BER ordering sentence for both models.
- 2026 scale change: `tables/holdout_2026_prevalence_aware_metrics_native_v1.csv`,
  `tables/holdout_2026_rating_distributions_pre_post_native_v1.csv`
  (prevalence vs genuine degradation decomposition; numeric fields did shift).
- Robustness: `notes/outlier_sensitivity_native_v1_notes.md` (verdict ROBUST),
  `notes/duplicate_feature_twin_leakage_check_native_v1_notes.md` +
  `tables/feature_twin_recheck_metrics_native_v1.csv` (76.71% twin rate; recall@20
  deltas +0.0088 / −0.0093).
- Disagreement: `notes/ber_co2_disagreement_native_v1_notes.md` + the two
  `tables/ber_co2_disagreement_profile_*.csv` (electric ×1.87 in high-BER-only;
  solid fuel ×6.0 in high-CO2-only).
- Priority score: `notes/priority_score_native_v1_notes.md` +
  `tables/priority_score_*.csv` (formula, band edges, stability; 17,751 dwellings
  enter P1 vs BER-only sorting).

### Limitations chapter

- The non-claims sections of `notes/priority_score_native_v1_notes.md` and
  `notes/results_summary_native_v1.md`.
- Audit findings to address: duplicate records (C-1), environment manifest gap (B-1 —
  scikit-learn 1.9.0 / scipy 1.17.1 / shap 0.52.0 / pandas 3.0.3 / numpy 2.4.6 /
  pyarrow 24.0.0, Python 3.14, seed 42), no version control (B-2, with the
  timestamp + sensitivity defence), and the unverifiable items in audit report §4.

## Headline numbers quick reference (all audit-verified)

- Raw 1,411,418 rows / 211 cols → canonical 1,411,418 × 216 → cleaned 1,151,242 × 248
  (retention 81.5663%).
- Splits: train 855,030 / val 108,362 / test 123,994 / 2026 holdout 63,787
  (after excluding 69 construction_age < 0).
- HGB test (top-20 targets): BER recall@20 0.6783, PR-AUC 0.5828, ROC-AUC 0.8973;
  CO2 recall@20 0.7485, PR-AUC 0.6180, ROC-AUC 0.9128.
- Disagreement cells: 888,165 / 197,377 / 32,856 / 32,844 (percentile-rank ≥ 0.80).
- Priority score: P1 = 230,249 rows; stable to weight (Jaccard ≥ 0.943), basis (0.968),
  caps (≥ 0.952); vs BER-only sorting Jaccard 0.857.
