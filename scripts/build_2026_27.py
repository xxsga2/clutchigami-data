import gzip
import json
import os
import re
from datetime import datetime
import numpy as np
import pandas as pd


def parse_clock_to_seconds(clock_val) -> int:
    """'PT06M02.00S' veya '06:02' gibi değerleri saniyeye çevirir."""
    if clock_val is None or (isinstance(clock_val, float) and np.isnan(clock_val)):
        return 0
    s = str(clock_val).strip()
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


def infer_season_label(dt: datetime) -> str:
    """NBA sezonunu 'YYYY_YY' formatında döndürür (Ağustos ve sonrası yeni sezon)."""
    start_year = dt.year if dt.month >= 8 else dt.year - 1
    end_two_digits = str((start_year + 1) % 100).zfill(2)
    return f"{start_year}_{end_two_digits}"


def is_preseason_row(row) -> bool:
    for col in ("gameType", "gameType_g", "periodType"):
        if col in row and row[col] is not None:
            val = str(row[col]).lower()
            if "pre" in val or "preseason" in val:
                return True
    game_id = str(row.get("gameId", ""))
    if len(game_id) >= 5 and game_id.startswith("1"):
        return True
    return False


def load_existing_gz(gz_path: str) -> dict:
    if os.path.exists(gz_path):
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "games" in data and "moments" in data:
                return data
    return {"games": {}, "moments": []}


def save_gz(gz_path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(gz_path)), exist_ok=True)
    with gzip.open(gz_path, "wt", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def build_2026_27(parquet_path: str, out_gz_path: str, target_season: str = "2026_27") -> None:
    existing = load_existing_gz(out_gz_path)
    existing_game_ids = set(existing["games"].keys())

    df = pd.read_parquet(parquet_path)
    if df.empty:
        save_gz(out_gz_path, existing)
        print("Parquet boş, mevcut arşiv korundu.")
        return

    df["dt_parsed"] = pd.to_datetime(df["gameDateTimeEst"], errors="coerce")
    df = df.dropna(subset=["dt_parsed", "gameId"])
    df["season_key"] = df["dt_parsed"].apply(infer_season_label)
    df["gameId_str"] = df["gameId"].astype(str)

    season_df = df[df["season_key"] == target_season].copy()
    if season_df.empty:
        save_gz(out_gz_path, existing)
        print(f"{target_season} sezonuna ait satır bulunamadı.")
        return

    new_games_added = 0
    new_moments_added = 0

    for game_id, gdf in season_df.groupby("gameId_str", sort=False):
        if game_id in existing_game_ids:
            continue

        gdf = gdf.sort_values(by=["period", "orderNumber", "actionNumber"], na_position="last")
        first_row = gdf.iloc[0]

        if is_preseason_row(first_row):
            continue

        max_period = pd.to_numeric(gdf["period"], errors="coerce").max()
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
        for _, r in gdf.iterrows():
            loc = str(r.get("location") or "").lower()
            tri = r.get("teamTricode")
            if isinstance(tri, str) and len(tri.strip()) == 3:
                tri = tri.strip().upper()
                if loc == "h" and not home_tri:
                    home_tri = tri
                elif loc == "v" and not away_tri:
                    away_tri = tri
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
                top_idx = pts_col.idxmax()
                top_r = gdf.loc[top_idx]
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
        q4_df = gdf[pd.to_numeric(gdf["period"], errors="coerce") == 4]
        for _, mrow in q4_df.iterrows():
            sh = mrow.get("scoreHome")
            sa = mrow.get("scoreAway")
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

            ms_rem = parse_clock_to_seconds(mrow.get("clock"))
            action_txt = str(mrow.get("description") or mrow.get("actionType") or "").strip()

            existing["moments"].append({
                "g": game_id,
                "o": outcome_code,
                "ms": ms_rem,
                "df": diff,
                "po": str(mrow.get("possession") or "any"),
                "tt": trailing_tri,
                "ac": action_txt,
            })
            new_moments_added += 1

    save_gz(out_gz_path, existing)
    print(f"Tamamlandı: +{new_games_added} yeni maç, +{new_moments_added} yeni Q4 moment eklendi -> {out_gz_path}")


if __name__ == "__main__":
    parquet_file = os.environ.get("PARQUET_PATH", "PlayByPlay.parquet")
    output_file = os.environ.get("OUT_GZ_PATH", "nba_2026_27.json.gz")
    build_2026_27(parquet_file, output_file, target_season="2026_27")
