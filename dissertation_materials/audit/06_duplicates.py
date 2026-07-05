"""AUDIT B5: exact full-row duplicates in the cleaned dataset.

Row-hash screen first (zero hash duplicates proves zero exact duplicates); any hash
candidates are confirmed exactly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "ber_clean_existing_native_v1.parquet"


def main() -> None:
    df = pd.read_parquet(CLEAN)
    print(f"cleaned rows: {len(df):,}, columns: {len(df.columns)}")
    hashes = pd.util.hash_pandas_object(df, index=False)
    duplicated = hashes.duplicated(keep=False)
    candidates = int(duplicated.sum())
    print(f"rows sharing a row-hash with another row: {candidates:,}")
    if candidates:
        exact = int(df.loc[duplicated].duplicated(keep=False).sum())
        groups = df.loc[duplicated].duplicated(keep="first").sum()
        print(f"exact full-row duplicate rows (confirmed): {exact:,} ({int(groups):,} surplus rows)")
    else:
        print("exact full-row duplicates: 0 (hash screen conclusive)")


if __name__ == "__main__":
    main()
