import gzip
import json
import os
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


def inspect_sample(parquet_path: str, out_gz_path: str) -> None:
    pf = pq.ParquetFile(parquet_path)
    last_batch_df = None
    for batch in pf.iter_batches(batch_size=100_000):
        last_batch_df = batch.to_pandas()

    if last_batch_df is not None and not last_batch_df.empty:
        print("LAST_BATCH_GAME_IDS:", last_batch_df["gameId"].astype(str).unique()[:10].tolist() if "gameId" in last_batch_df.columns else [], flush=True)
        r = last_batch_df.iloc[-1].to_dict()
        cleaned = {}
        for k, v in r.items():
            try:
                if v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v) != "nan":
                    cleaned[k] = str(v)
            except Exception:
                cleaned[k] = str(v)
        print("LAST_ROW_PRESENT_COLS:", json.dumps(cleaned, ensure_ascii=False), flush=True)

    existing = load_existing_gz(out_gz_path)
    save_gz(out_gz_path, existing)


if __name__ == "__main__":
    parquet_file = os.environ.get("PARQUET_PATH", "PlayByPlay.parquet")
    output_file = os.environ.get("OUT_GZ_PATH", "nba_2026_27.json.gz")
    inspect_sample(parquet_file, output_file)
