# BER Retrofit Prioritisation

MSc Business Analytics dissertation looking at a simple question: if you can only
retrofit a limited number of Irish homes, which ones should come first?

The work uses the SEAI Building Energy Rating (BER) dataset to describe modelled
energy and CO₂ patterns across the existing dwelling stock, builds a restricted
"screening" model to see how far a small set of easily observed features gets you,
explains that model with SHAP, and then turns the results into a transparent,
BER-based technical priority score.

## Research question

Which dwelling characteristics best explain high modelled residential energy demand
and CO₂ emissions in Ireland, and can low-information BER features support a
transparent technical retrofit prioritisation?

## Data

The analysis is based on the national BER dataset published through the SEAI BER
Research Tool. The raw download is a single large Excel workbook (~840 MB, 211
columns, just over 1.05 million rows), so it is **not** committed to this repo. It
can be downloaded from SEAI directly.

The pipeline extracts a canonical parquet copy (all original columns preserved plus a
few helper fields) and then produces a cleaned existing-dwellings dataset of about
824k records, which is what the EDA, model and scoring steps actually run on. The
assessment-year range is 2009–2026.

Everything under `data/` and `outputs/` is generated locally and git-ignored.

## Approach

The pipeline runs roughly in this order:

1. Audit and profile the raw workbook.
2. Build a canonical parquet extract and a cleaned existing-dwellings dataset.
3. Pre-analysis validation and exploratory data analysis.
4. A restricted screening model (Model A) that tries to flag high energy / high
   emission dwellings from a small number of observable features.
5. SHAP explanations for that model.
6. A BER-based technical priority score, with quintile priority bands.
7. Sensitivity checks (outlier caps, score weighting, feature exclusions) and a
   county-level mapping of the results.

`BerRating` and `CO2Rating` are themselves calculated DEAP outputs, so the modelling
deliberately leans on a low-information screening framing rather than claiming to
predict real-world energy use. The scripts suffixed `native_v1` are the current
pipeline, rebuilt from the native SEAI download; the earlier numbered scripts are the
first pass from a narrower Excel extract and are kept for reference.

## Repository layout

```
src/                     analysis pipeline (numbered, run in order)
notebooks/               initial data audit notebook
audit/                   standalone data-integrity checks
reports/notes/           methodology and decision logs written along the way
dissertation_materials/  figures, tables and audit outputs used in the write-up
```

## Running it

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Put the SEAI workbook where the early scripts expect it (see the paths near the top of
`src/12_audit_native_ber_download_v1.py`), then run the `src/*.py` scripts in numeric
order. Each stage writes its outputs under `data/` or `outputs/` and generally does not
overwrite earlier results.

## Scope and limitations

This is a technical prioritisation based on modelled BER asset performance. It does
**not** measure actual household energy use or actual retrofit savings, and it makes no
cost-effectiveness or equity claims — the dataset simply doesn't contain retrofit cost,
income, deprivation or fuel-poverty variables. Cost and equity overlays, clustering /
archetypes and a fuller technical model are noted as possible extensions rather than
part of the core argument.
