import gc
import gzip
import json
import os
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def parse_clock_to_seconds(clock_val) -> int:
    if clock_val is None or (isinstance(clock_val, float) and np.isnan(clock_val)):
        return 0
    s = str(clock_val).strip()
    if not s or s.lower() == "none":
        return 0
    m = re.match(r"^PT(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$", s)
    if m:
        mins = int(m.group(1) or 0)
        secs = float(m.group(2) or 0)
        return int(round(mins * 60 + secs))
    if ":" in s:
        parts = s.split(":")
        try:
            return int(float(parts[0]) * 60 + float(parts[1]))
        except ValueError:
            return 0
    try:
        return int(float(s))
    except ValueError:
        return 0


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


def extract_2026_27_rows(parquet_path: str) -> pd.DataFrame:
    pf = pq.ParquetFile(parquet_path)
    available_cols = set(pf.schema_arrow.names)

    max_dt = None
    sample_2026_dec = []
    check_cols = [c for c in ["gameDateTimeEst", "gameId"] if c in available_cols]
    for b in pf.iter_batches(batch_size=100_000, columns=check_cols or None):
        bdf = b.to_pandas()
        if "gameDateTimeEst" in bdf.columns and not bdf.empty:
            s = pd.to_datetime(bdf["gameDateTimeEst"], errors="coerce").dropna()
            if not s.empty:
                b_max = s.max()
                if max_dt is None or b_max > max_dt:
                    max_dt = b_max
            dec_mask = bdf["gameDateTimeEst"].astype(str).str.contains("2026-12", na=False)
            if dec_mask.any() and len(sample_2026_dec) < 5:
                cols_pick = [c for c in ["gameId", "gameDateTimeEst"] if c in bdf.columns]
                sample_2026_dec.extend(bdf.loc[dec_mask, cols_pick].head(5).to_dict("records"))
    print("REAL_MAX_DT:", max_dt)
    print("SAMPLE_2026_12:", sample_2026_dec)

    wanted_cols = [
        "gameId",
        "gameDateTimeEst",
        "period",
        "orderNumber",
        "actionNumber",
        "scoreHome",
        "scoreAway",
        "location",
        "teamTricode",
        "opponentteamName",
        "playerteamName",
        "playerFullName",
        "pointsTotal",
        "reboundTotal",
        "assistTotal",
        "stealTotal",
        "blockTotal",
        "clock",
        "possession",
        "description",
        "actionType",
        "gameType",
        "gameType_g",
        "periodType",
    ]
    read_cols = [c for c in wanted_cols if c in available_cols]

    chunks = []
    for batch in pf.iter_batches(batch_size=100_000, columns=read_cols):
        sub = batch.to_pandas()
        if sub.empty or "gameDateTimeEst" not in sub.columns or "gameId" not in sub.columns:
            continue

        dt_s = pd.to_datetime(sub["gameDateTimeEst"], errors="coerce")
        start_y = np.where(dt_s.dt.month >= 8, dt_s.dt.year, dt_s.dt.year - 1)
        end_two = np.mod(start_y + 1, 100)
        season_s = (
            pd.Series(start_y, index=sub.index).astype(str)
            + "_"
            + pd.Series(end_two, index=sub.index).astype(str).str.zfill(2)
        )

        m
