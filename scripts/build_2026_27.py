import gzip
import json
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def load_existing_gz(gz_path: str) -> dict:
    if os.path.exists(gz_path):
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "games" in data and "moments" in data:
                return data
    return {"games": {}, "moments": []}


def save_gz(gz_path: str, data: dict) -> None:
    parent = os.path.dirname(os.path.abspath(gz_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def is_present(val) -> bool:
    if val is None:
        return False
    if isinstance(val, (list, tuple, np.ndarray, pd.Series)):
        return len(val) > 0
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    return str(val).strip() != ""


def inspect_226_sample(parquet_path: str, out_gz_path: str) -> None:
    pf = pq.ParquetFile(parquet_path)
    sample_rows = []
    for batch in pf.iter_batches(batch_size=100_000):
        df = batch.to_pandas()
        if "gameId" in df.columns:
            m = df["gameId"].astype(str) == "22600001"
            if m.any():
                sub = df.loc[m]
                for _, r in sub.head(3).iterrows():
                    non_null = {k: v for k, v in r.to_dict().items() if is_present(v)}
                    sample_rows.append(non_null)
                break

    print("NON_NULL_22600001_ROWS:", json.dumps(sample_rows, default=str, ensure_ascii=False), flush=True)
    existing = load_existing_gz(out_gz_path)
    save_gz(out_gz_path, existing)


if __name__ == "__main__":
    parquet_file = os.environ.get("PARQUET_PATH", "PlayByPlay.parquet")
    output_file = os.environ.get("OUT_GZ_PATH", "nba_2026_27.json.gz")
    inspect_226_sample(parquet_file, output_file)
