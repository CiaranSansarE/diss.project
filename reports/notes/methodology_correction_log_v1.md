# Methodology Correction Log v1

## 1. Reason for correction

After reviewing the cleaned dataset and planned methodology, an important target-leakage and tautology risk was identified. `BerRating` and `CO2Rating` are calculated outputs of the BER/DEAP process. If detailed BER input variables are used as predictors, a machine-learning model may largely reconstruct the BER calculation rather than discover a genuinely independent predictive relationship.

This matters especially because the available BER variables include technical inputs such as U-values, heating-system efficiencies, geometry, ventilation, and other fabric/system fields that are close to the calculation process used to produce BER and CO2 outputs.

## 2. Why this matters

This issue weakens the original RQ2 framing:

> Do machine-learning models improve prediction accuracy compared with transparent regression baselines?

High model performance under that framing may simply reflect the deterministic or near-deterministic relationship between DEAP inputs and BER outputs. A very high R2 would not necessarily prove that the model has discovered an independent predictive contribution; it may instead show that the model has learned the BER/DEAP calculation logic from variables that already encode it.

## 3. Corrected interpretation

`BerRating` and `CO2Rating` remain valid outcomes, but they must be framed as modelled asset-performance outcomes. The dissertation should not claim to predict actual household energy use or discover causal energy drivers.

The BER data should be used to support:

- explanation of modelled energy/CO2 drivers,
- screening-level prediction from restricted observable features,
- retrofit archetype development,
- priority-score construction.

This corrected framing preserves the value of the BER dataset while avoiding overclaims about real-world household energy behaviour or independent prediction from calculation inputs.

## 4. Revised modelling strategy

### Model A: Restricted screening model

**Purpose:** A genuine predictive model using low-information, policy-observable variables.

Use only variables such as:

- `countyname`
- `dwellingtypedescr`
- `construction_period`
- `year_of_construction` or age band
- `groundfloorarea_sq_m`
- `mainspaceheatingfuel`
- `mainwaterheatingfuel`
- `ventilationmethod`, if retained as observable
- `assessment_year`, cautiously
- `purposeofrating`, sensitivity only if used

Do **not** include detailed technical DEAP inputs such as:

- U-values
- heating-system efficiencies
- detailed renewable production/consumption fields
- delivered-energy components
- primary-energy components
- CO2 component outputs
- EPC/CPC
- variables that directly encode the BER calculation

**Research question:** How well can high-energy or high-emission dwellings be identified using a restricted set of low-cost observable features?

### Model B: Full technical explanatory model

**Purpose:** An explanatory and diagnostic model, not proof of independent predictive power.

This model may include detailed technical BER variables such as:

- U-values
- heating efficiencies
- ventilation
- geometry
- fabric/system fields

Interpretation must be cautious:

- High R2 is expected.
- The model is explaining how BER/DEAP inputs relate to BER/CO2 outputs.
- SHAP is used for model explanation, not causal inference.
- This model should not be presented as an independent prediction of real-world energy use.

## 5. Revised research question/sub-question wording

The main research question remains:

> Which dwelling and location characteristics best explain modelled residential energy demand and CO2 emissions in Ireland, and how can explainable machine learning support more cost-effective and equitable retrofit prioritisation?

The modelling sub-question is revised from:

> Do machine-learning models improve prediction accuracy compared with transparent regression baselines?

To:

> How much predictive performance can be achieved using a restricted set of low-information dwelling features, and how does this compare with models using detailed BER technical inputs?

Additional sub-question:

> What does the difference between restricted and full technical models imply for low-cost retrofit screening and BER-based decision support?

## 6. Revised priority-score logic

For homes already in the BER dataset, the priority score should mainly use observed cleaned BER/CO2 outputs rather than predicted values. For certified homes, `berrating` and `co2rating` are already available after cleaning, so predictions should not replace observed cleaned outcomes.

The priority score should use:

- observed cleaned `berrating`
- observed cleaned `co2rating`
- dwelling archetype
- heating fuel
- construction period
- floor area
- `uncertainty_penalty`
- cost/equity overlays later if available

ML supports the priority score by:

- explaining key drivers,
- identifying high-risk homes where detailed BER inputs are unavailable,
- helping define archetypes,
- testing whether low-information screening is possible.

## 7. Revised treatment of negative BER/CO2 values

Non-positive `BerRating` and negative `CO2Rating` values should not be described too strongly as impossible. They may reflect high-renewable/export edge cases or DEAP artefacts.

They were excluded from the main retrofit-need modelling sample because they are rare edge cases and not central to identifying high-energy or high-emissions retrofit priority. They should be reported transparently as a scope decision and sensitivity issue.

## 8. Data extract issue

The current cleaned dataset was created from a selected extract rather than the full 211-column workbook. This is acceptable for v1 cleaning, but a wider canonical extract should be created before modelling so the project is not locked into a narrow pre-EDA column set.

Recommendation: create a wider parquet extract from the raw workbook containing either:

- all 211 columns, if feasible, or
- a 60-80 column candidate superset covering identifiers, targets, form, fabric, heating, hot water, ventilation, renewables, geography, date fields, and data-quality fields.

This wider extract should preserve data lineage and make later feature-set decisions reproducible.

## 9. Train/test split decision

This decision should be documented before modelling:

- Descriptive EDA may use the full cleaned dataset.
- Any modelling feature selection and model development should be based on the training data only.
- Final performance should be evaluated on an untouched test set.

Proposed split:

- Train: 2009-2023
- Validation: 2024
- Test: 2025-2026

The exact split should be checked against year-level sample sizes before modelling.

## 10. BER 2026 scale-change issue

The dataset includes assessment year 2026. Before modelling, create a flag for assessments after the 2026 BER display-scale change, if exact dates are available.

The main analysis should either:

- exclude post-change records from the main model, or
- include them but test sensitivity with and without those records.

Continuous `BerRating` and `CO2Rating` outcomes remain preferable to relying only on display rating bands, but temporal comparability still needs to be checked.

## 11. Updated dissertation positioning

The dissertation is no longer framed as simply predicting BER ratings using BER inputs. Instead, it is framed as an explainable retrofit-prioritisation framework that uses BER as modelled asset-performance data. The modelling contribution is split between low-information screening and full technical explanation. This avoids tautological claims while preserving the value of SHAP, clustering, and priority scoring.
