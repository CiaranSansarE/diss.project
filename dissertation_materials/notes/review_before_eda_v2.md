# Review Before EDA v2

## Confirmed

- raw Excel preserved
- canonical all-column parquet created
- v2 cleaned dataset created
- v1 superseded
- methodology correction documented
- target leakage risk addressed
- feature groups separated by leakage risk
- post-2026 BER scale-change records flagged
- temporal split proposed
- cleaning rationale documented

## To review before proceeding

- Is the v2 cleaning rationale acceptable?
- Are the target-outlier thresholds acceptable for dissertation v1?
- Is the restricted screening model feature set acceptable?
- Is the full technical model clearly framed as explanatory?
- Are we comfortable keeping post-scale-change records flagged rather than excluding them?
- Is the proposed temporal split reasonable?
- Are notes clear enough for supervisor review?

## Next step after review

Run EDA v2 using:

`src/06_eda_v2.py`
