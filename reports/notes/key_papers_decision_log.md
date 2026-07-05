# Key Papers Decision Log

## Focused dissertation scope

The core project is now a BER-based technical prioritisation dissertation. It uses the cleaned SEAI BER v2 dataset to describe modelled energy/CO2 patterns, build a restricted screening model, explain that model with SHAP, and create a transparent technical priority score. It does not claim actual household energy use, actual retrofit savings, cost-effectiveness, or equity impacts.

## Core vs optional components

Core components are data validation and cleaning, EDA v2, restricted screening model / Model A, SHAP on Model A, BER-based technical priority score, and simple sensitivity checks.

Optional/stretch components are full technical Model B, clustering/archetypes, cost/equity overlays, marginal abatement cost curves, and a dashboard. The full technical explanatory model and clustering may still be attempted after the core dissertation is complete, but they are no longer required for the main dissertation argument.

## Core 3 papers

### Which homes, where first? (2026)

**Role:** Methodological blueprint.

**How it shaped decisions:**

- ML + SHAP + prioritisation structure, adapted to a focused Model A dissertation.
- Decision-support framing rather than prediction accuracy alone.
- Retrofit-priority scoring as an applied output, not just a modelling exercise.
- Still useful after the methodology correction, but adapted to prioritise restricted screening and treat full technical modelling/clustering as optional stretch work.

**Word comment:** This paper informed the decision to structure the dissertation around restricted prediction, explainability, and transparent technical prioritisation, while adapting the approach to avoid tautological BER-input prediction and over-broad scope.

### Raushan et al. (2024)

**Role:** Irish BER/EPC validation anchor.

**How it shaped decisions:**

- Audit before modelling.
- Canonical extract.
- Cleaning log.
- Cleaning rationale table.
- Data-quality flags.
- Uncertainty penalty.
- Clear data lineage from raw to canonical to cleaned v2.

**Word comment:** This paper informed the decision to treat BER data validation and data lineage as formal methodology stages before modelling.

### Coyne & Denny (2021)

**Role:** Conceptual guardrail.

**How it shaped decisions:**

- BER/EPC does not equal measured household energy use.
- Avoid claiming actual savings.
- Treat `berrating` and `co2rating` as modelled asset-performance outcomes.
- Avoid overclaiming full technical ML models as independent predictive discovery.

**Word comment:** This paper informed the decision to frame the project as BER-based asset-performance prioritisation rather than prediction of actual household energy consumption.

## Supporting Papers

- **Meles, Farrell & Curtis (2023):** supports performance-gap caution and reinforces that asset ratings should not be treated as direct evidence of measured household energy use.
- **Lynch, Tovar Reanos & Farrell (2026):** provides Irish heat-decarbonisation policy context and helps frame retrofit prioritisation as a practical policy problem.
- **Curtis, Grilli & Lynch (2024):** highlights delivery barriers, disruption, and feasibility considerations that may matter when interpreting priority scores.
- **Kren et al. (2025):** supports attention to tenure, rental-sector constraints, finance barriers, and equity issues if these overlays are added later.
- **Alrasheed & Mourshed (2024):** supports clustering and archetype methods for housing energy analysis if attempted as optional/stretch work.
- **Chen et al. (2023):** supports interpretable machine learning and SHAP-style explanation for decision-support modelling.

## Current Project Implications

| Project decision | Paper support | Current project output |
| --- | --- | --- |
| Validate and profile the BER dataset before modelling | Raushan et al. (2024) | `data_audit_notes.md`, `full_profile_notes.md`, `target_outlier_audit_notes.md` |
| Preserve raw-to-canonical-to-cleaned data lineage | Raushan et al. (2024) | `ber_canonical_all_columns.parquet`, `ber_clean_existing_v2.parquet`, `canonical_extract_notes.md` |
| Treat BER outcomes as asset-performance indicators | Coyne & Denny (2021) | Main targets are `berrating` and `co2rating`; no claims about actual metered consumption |
| Use ML as explainable decision support | Which homes, where first? (2026); Chen et al. (2023) | Core Model A, SHAP, top-risk screening evaluation, and technical priority-score workflow |
| Separate low-information screening from full technical explanation | Methodological correction based on target-leakage risk | `feature_group_inventory_v2.csv`, `methodology_decision_log.md` |
| Avoid overclaiming household energy savings | Coyne & Denny (2021); Meles, Farrell & Curtis (2023) | Dissertation wording frames results as BER-based retrofit-prioritisation evidence |
| Keep Model B and clustering optional | Scope control; target-leakage prevention | The main dissertation argument now rests on data validation, EDA, Model A, SHAP, and BER-based technical prioritisation |
