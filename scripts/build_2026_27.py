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

    print("REAL_MAX_DT:", max_dt, flush=True)
    print("SAMPLE_2026_12:", sample_2026_dec, flush=True)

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

        m = dt_s.notna() & sub["gameId"].notna() & (season_s == "2026_27")
        if m.any():
            filtered = sub.loc[m].copy()
            filtered["dt_parsed"] = dt_s.loc[m]
            filtered["gameId_str"] = filtered["gameId"].astype(str)
            chunks.append(filtered)

        del sub, dt_s, start_y, end_two, season_s

    if not chunks:
        return pd.DataFrame()

    out = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    return out


def build_2026_27(parquet_path: str, out_gz_path: str) -> None:
    existing = load_existing_gz(out_gz_path)
    existing_game_ids = set(existing["games"].keys())

    season_df = extract_2026_27_rows(parquet_path)
    if season_df.empty:
        save_gz(out_gz_path, existing)
        print("2026_27 sezonuna ait satır bulunamadı.", flush=True)
        return

    new_games_added = 0
    new_moments_added = 0

    for game_id, gdf in season_df.groupby("gameId_str", sort=False):
        if game_id in existing_game_ids:
            continue

        sort_cols = [c for c in ["period", "orderNumber", "actionNumber"] if c in gdf.columns]
        if sort_cols:
            gdf = gdf.sort_values(by=sort_cols, na_position="last")

        first_row = gdf.iloc[0]

        is_pre = False
        for col in ("gameType", "gameType_g", "periodType"):
            if col in gdf.columns and pd.notna(first_row.get(col)):
                if "pre" in str(first_row.get(col)).lower():
                    is_pre = True
                    break
        if is_pre or str(game_id).startswith("1"):
            continue

        periods = pd.to_numeric(gdf["period"], errors="coerce")
        max_period = periods.max()
        if pd.isna(max_period) or max_period < 4:
            continue

        last_row = gdf.iloc[-1]
        home_final = last_row.get("scoreHome")
        away_final = last_row.get("scoreAway")
        if pd.isna(home_final) or pd.isna(away_final):
            continue

        home_final_i = int(float(home_final))
        away_final_i = int(float(away_final))

        home_tri = None
        away_tri = None
        if "location" in gdf.columns and "teamTricode" in gdf.columns:
            for r in gdf.itertuples(index=False):
                loc = str(getattr(r, "location", "") or "").lower()
                tri = getattr(r, "teamTricode", None)
                if isinstance(tri, str) and len(tri.strip()) == 3:
                    tri_u = tri.strip().upper()
                    if loc == "h" and not home_tri:
                        home_tri = tri_u
                    elif loc == "v" and not away_tri:
                        away_tri = tri_u
                if home_tri and away_tri:
                    break

        if not away_tri:
            away_tri = str(first_row.get("opponentteamName") or "AWY")[:3].upper()
        if not home_tri:
            home_tri = str(first_row.get("playerteamName") or "HME")[:3].upper()

        dt = first_row["dt_parsed"]
        matchup_str = f"{away_tri} @ {home_tri}"
        date_str = dt.strftime("%-d %b %Y") if os.name != "nt" else dt.strftime("%#d %b %Y")
        final_score_str = f"{away_final_i} - {home_final_i}"

        st_player = "N/A"
        st_pts = st_reb = st_ast = st_stl = st_blk = 0
        if "playerFullName" in gdf.columns:
            player_rows = gdf[gdf["playerFullName"].notna()]
            if not player_rows.empty:
                pts_col = pd.to_numeric(player_rows.get("pointsTotal"), errors="coerce").fillna(0)
                top_r = gdf.loc[pts_col.idxmax()]
                st_player = str(top_r.get("playerFullName") or "N/A")
                st_pts = int(float(top_r.get("pointsTotal") or 0))
                st_reb = int(float(top_r.get("reboundTotal") or 0))
                st_ast = int(float(top_r.get("assistTotal") or 0))
                st_stl = int(float(top_r.get("stealTotal") or 0))
                st_blk = int(float(top_r.get("blockTotal") or 0))

        existing["games"][game_id] = {
            "m": matchup_str,
            "y": int(dt.year),
            "d": date_str,
            "fs": final_score_str,
            "st": {
                "player": st_player,
                "pts": st_pts,
                "reb": st_reb,
                "ast": st_ast,
                "stl": st_stl,
                "blk": st_blk,
            },
        }
        new_games_added += 1

        is_ot = max_period > 4
        q4_df = gdf[periods == 4]
        for r in q4_df.itertuples(index=False):
            sh = getattr(r, "scoreHome", np.nan)
            sa = getattr(r, "scoreAway", np.nan)
            if pd.isna(sh) or pd.isna(sa):
                continue
            sh_i = int(float(sh))
            sa_i = int(float(sa))
            diff = abs(sh_i - sa_i)

            if sh_i < sa_i:
                trailing_tri = home_tri
                trailing_won = home_final_i > away_final_i
            elif sa_i < sh_i:
                trailing_tri = away_tri
                trailing_won = away_final_i > home_final_i
            else:
                trailing_tri = "nan"
                trailing_won = False

            outcome_code = (
                ("OT_WIN" if trailing_won else "OT_LOSS")
                if is_ot
                else ("REG_WIN" if trailing_won else "REG_LOSS")
            )

            clock_val = getattr(r, "clock", None)
            poss_val = getattr(r, "possession", "any")
            desc_val = getattr(r, "description", None)
            act_val = getattr(r, "actionType", None)
            action_txt = str(desc_val if pd.notna(desc_val) and str(desc_val).strip() else (act_val or "")).strip()

            existing["moments"].append({
                "g": game_id,
                "o": outcome_code,
                "ms": parse_clock_to_seconds(clock_val),
                "df": diff,
                "po": str(poss_val if pd.notna(poss_val) else "any"),
                "tt": trailing_tri,
                "ac": action_txt,
            })
            new_moments_added += 1

    save_gz(out_gz_path, existing)
    print(f"Tamamlandı: +{new_games_added} yeni maç, +{new_moments_added} yeni Q4 moment eklendi -> {out_gz_path}", flush=True)


if __name__ == "__main__":
    parquet_file = os.environ.get("PARQUET_PATH", "PlayByPlay.parquet")
    output_file = os.environ.get("OUT_GZ_PATH", "nba_2026_27.json.gz")
    build_2026_27(parquet_file, output_file)
