"""AUDIT D: independent recompute of all claimed HGB test metrics.

Uses the saved per-row test predictions only (no model loading, no repo metric code).
Own implementations of precision/recall@k; sklearn for PR-AUC / ROC-AUC.
Also checks the precision/recall identity, tie sensitivity at the @k cutoffs, and that
the stored binary target columns equal (rating >= persisted training threshold).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "outputs" / "model_outputs" / "model_a_test_predictions_native_v1.parquet"
THRESHOLDS = ROOT / "outputs" / "tables" / "model_a_train_thresholds_native_v1.csv"

# Claimed test-set table (HGB), as provided for audit.
CLAIMS = {
    "high_ber_top_10_percent": {"prev": 0.0665, "p10": 0.4049, "r10": 0.6093, "p20": 0.2727, "r20": 0.8205, "ap": 0.5144, "roc": 0.9223},
    "high_ber_top_20_percent": {"prev": 0.1332, "p10": 0.5925, "r10": 0.4449, "p20": 0.4517, "r20": 0.6783, "ap": 0.5828, "roc": 0.8973},
    "high_co2_top_10_percent": {"prev": 0.0548, "p10": 0.3591, "r10": 0.6558, "p20": 0.2417, "r20": 0.8826, "ap": 0.5634, "roc": 0.9379},
    "high_co2_top_20_percent": {"prev": 0.1170, "p10": 0.5718, "r10": 0.4886, "p20": 0.4380, "r20": 0.7485, "ap": 0.6180, "roc": 0.9128},
}
TARGET_TO_RATING = {
    "high_ber_top_10_percent": "berrating",
    "high_ber_top_20_percent": "berrating",
    "high_co2_top_10_percent": "co2rating",
    "high_co2_top_20_percent": "co2rating",
}


def at_k(y: np.ndarray, scores: np.ndarray, fraction: float) -> tuple[float, float, int, int]:
    """Precision/recall at top ceil(fraction*n), stable descending sort (ties by row order)."""
    n = len(y)
    k = int(math.ceil(n * fraction))
    order = np.argsort(-scores, kind="mergesort")
    selected = order[:k]
    tp = int(y[selected].sum())
    positives = int(y.sum())
    return tp / k, tp / positives, tp, k


def tie_at_cutoff(scores: np.ndarray, fraction: float) -> int:
    """How many rows share the score at the @k boundary (tie-sensitivity)."""
    n = len(scores)
    k = int(math.ceil(n * fraction))
    cutoff = np.sort(scores)[::-1][k - 1]
    return int((scores == cutoff).sum())


def status(claimed: float, recomputed: float, tolerance: float) -> str:
    return "VERIFIED" if abs(claimed - recomputed) <= tolerance else "DISCREPANCY"


def main() -> None:
    df = pd.read_parquet(PREDICTIONS)
    print(f"test prediction rows: {len(df):,} (claimed test split 123,994)")
    thresholds = pd.read_csv(THRESHOLDS).set_index("target_name")["threshold_value"]

    print("\n=== stored targets vs (rating >= persisted threshold) ===")
    for target, rating in TARGET_TO_RATING.items():
        recomputed = (pd.to_numeric(df[rating], errors="coerce") >= float(thresholds[target])).astype(int)
        mismatches = int((recomputed != df[target].astype(int)).sum())
        print(f"[{'VERIFIED' if mismatches == 0 else 'DISCREPANCY'}] {target}: target-column mismatches={mismatches}")

    print("\n=== claimed metric table (tolerance 0.00005 on 4dp-rounded claims) ===")
    for target, claims in CLAIMS.items():
        y = df[target].astype(int).to_numpy()
        scores = df[f"pred_proba_hgb_{target}"].to_numpy(dtype=float)
        prevalence = float(y.mean())
        p10, r10, tp10, k10 = at_k(y, scores, 0.10)
        p20, r20, tp20, k20 = at_k(y, scores, 0.20)
        ap = float(average_precision_score(y, scores))
        roc = float(roc_auc_score(y, scores))
        rows = [
            ("prevalence", claims["prev"], prevalence),
            ("precision@10", claims["p10"], p10),
            ("recall@10", claims["r10"], r10),
            ("precision@20", claims["p20"], p20),
            ("recall@20", claims["r20"], r20),
            ("PR-AUC (average_precision_score)", claims["ap"], ap),
            ("ROC-AUC (continuous scores)", claims["roc"], roc),
        ]
        print(f"\n{target}:")
        for label, claimed, recomputed in rows:
            print(f"  [{status(claimed, round(recomputed, 4), 0.00005)}] {label}: claimed={claimed} recomputed={recomputed:.6f}")
        # Identity: precision@k * k == recall@k * positives == TP (must hold exactly).
        positives = int(y.sum())
        identity10 = math.isclose(p10 * k10, r10 * positives) and int(round(p10 * k10)) == tp10
        identity20 = math.isclose(p20 * k20, r20 * positives) and int(round(p20 * k20)) == tp20
        print(f"  [{'VERIFIED' if identity10 and identity20 else 'DISCREPANCY'}] identity P@k*k == R@k*positives == TP "
              f"(k10={k10}, k20={k20}, TP10={tp10}, TP20={tp20})")
        distinct = len(np.unique(scores))
        ties10 = tie_at_cutoff(scores, 0.10)
        ties20 = tie_at_cutoff(scores, 0.20)
        print(f"  [INFO] distinct scores: {distinct:,}; rows tied at @10 cutoff: {ties10}; at @20 cutoff: {ties20}")
        print(f"  [INFO] k = ceil(fraction * n_test): k10={k10} ({k10/len(y):.6f} of test), k20={k20} ({k20/len(y):.6f})")


if __name__ == "__main__":
    main()
