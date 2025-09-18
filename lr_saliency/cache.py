from __future__ import annotations

import os
import pandas as pd


def maybe_load_cache(path: str) -> pd.DataFrame | None:
    if not path or not os.path.exists(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    if ext in [".csv", ".tsv"]:
        sep = "," if ext == ".csv" else "\t"
        return pd.read_csv(path, sep=sep)
    return None


def save_cache(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ext = os.path.splitext(path)[1].lower()
    if ext in [".parquet", ".pq"]:
        df.to_parquet(path, index=False)
    elif ext in [".csv", ".tsv"]:
        sep = "," if ext == ".csv" else "\t"
        df.to_csv(path, index=False, sep=sep)
    else:
        # default to parquet
        df.to_parquet(path + ".parquet", index=False)


