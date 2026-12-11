import gc
import gzip
import json
import os
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TEAM_NICKNAMES = {
    "ATL": "Hawks", "BOS": "Celtics", "BKN": "Nets", "CHA": "Hornets",
    "CHI": "Bulls", "CLE": "Cavaliers", "DAL": "Mavericks", "DEN": "Nuggets",
    "DET": "Pistons", "GSW": "Warriors", "HOU": "Rockets", "IND": "Pacers",
    "LAC": "Clippers", "LAL": "Lakers", "MEM": "Grizzlies", "MIA": "Heat",
    "MIL": "Bucks", "MIN": "Timberwolves", "NOP": "Pelicans", "NYK": "Knicks",
    "OKC": "Thunder", "ORL": "Magic", "PHI": "76ers", "PHX": "Suns",
    "POR": "Trail Blazers", "SAC": "Kings", "SAS": "Spurs", "TOR": "Raptors",
    "UTA": "Jazz", "WAS": "Wizards",
}

NAME_TO_TRI = {v.lower(): k for k, v in TEAM_NICKNAMES.items()}
NAME_TO_TRI.update({
    "brooklyn": "BKN", "golden state": "GSW", "la clippers": "LAC", "los angeles clippers": "LAC",
    "la lakers": "LAL", "los angeles lakers": "LAL", "new orleans": "NOP", "new york": "NYK",
    "oklahoma city": "OKC", "san antonio": "SAS", "philadelphia": "PHI", "phoenix": "PHX",
    "portland": "POR", "sacramento": "SAC", "toronto": "TOR", "utah": "UTA", "washington": "WAS",
})


def norm_game_id(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def to_tricode(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    u = s.upper()
    if u in TEAM_NICKNAMES:
        return u
    low = s.lower()
    if low in NAME_TO_TRI:
        return NAME_TO_TRI[low]
    for nick, tri in NAME_TO_TRI.items():
        if nick in low:
            return tri
    return u[:3] if len(u) >= 3 else ""


def format_team_display(tri_or_name: str) -> str:
    tri = to_tricode(tri_or_name)
    if tri in TEAM_NICKNAMES:
        return TEAM_NICKNAMES[tri]
    return str(tri_or_name).strip()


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


def load_games_meta(games_csv_path: str) -> dict:
    meta = {}
    if not os.path.exists(games_csv_path):
        return meta
    gdf = pd.read_csv(games_csv_path, low_memory=False)
    if "gameId" not in gdf.columns:
        return meta

    gdf["gid"] = gdf["gameId"].apply(norm_game_id)
    gdf = gdf[gdf["gid"].str.startswith("226")]

    for _, r in gdf.iterrows():
        gid = r["gid"]
        dt = pd.to_datetime(r.get("gameDateTimeEst") or r.get("gameDate"), errors="coerce")
        away_name = r.get("awayteamName") or r.get("visitorTeamName") or r.get("awayTeam") or ""
        home_name = r.get("hometeamName") or r.get("homeTeamName") or r.get("homeTeam") or ""
        away_tri = to_tricode(r.get("awayteamTricode") or away_name)
        home_tri = to_tricode(r.get("hometeamTricode") or home_name)
        away_disp = format_team_display(away_name or away_tri)
        home_disp = format_team_display(home_name or home_tri)

        meta[gid] = {
            "dt": dt if pd.notna(dt) else None,
            "away_tri": away_tri,
            "home_tri": home_tri,
            "away_disp": away_disp,
            "home_disp": home_disp,
            "away_score": r.get("awayScore"),
            "home_score": r.get("homeScore"),
        }
    return meta


def load_player_leaders(player_csv_path: str) -> dict:
    leaders = {}
    if not os.path.exists(player_csv_path):
        return leaders

    header = pd.read_csv(player_csv_path, nrows=0).columns.tolist()
    col_map = {c.lower(): c for c in header}

    gid_col = col_map.get("gameid")
    pts_col = col_map.get("points") or col_map.get("pointstotal")
    if not gid_col or not pts_col:
        return leaders

    desired_lower = [
        "gameid", "firstname", "lastname", "playerfullname", "playername",
        "points", "pointstotal", "reboundstotal", "reboundtotal",
        "assists", "assisttotal", "steals", "stealtotal", "blocks", "blocktotal",
    ]
    read_cols = [col_map[c] for c in desired_lower if c in col_map]

    chunks = []
    for chunk in pd.read_csv(player_csv_path, usecols=read_cols, chunksize=200_000, low_memory=False):
        chunk["gid"] = chunk[gid_col].apply(norm_game_id)
        sub = chunk[chunk["gid"].str.startswith("226")].copy()
        if not sub.empty:
            chunks.append(sub)

    if not chunks:
        return leaders

    pdf = pd.concat(chunks, ignore_index=True)
    pdf["pts_num"] = pd.to_numeric(pdf[pts_col], errors="coerce").fillna(-1)

    reb_col = col_map.get("reboundstotal") or col_map.get("reboundtotal")
    ast_col = col_map.get("assists") or col_map.get("assisttotal")
    stl_col = col_map.get("steals") or col_map.get("stealtotal")
    blk_col = col_map.get("blocks") or col_map.get("blocktotal")
    full_col = col_map.get("playerfullname") or col_map.get("playername")
    fn_col = col_map.get("firstname")
    ln_col = col_map.get("lastname")

    for gid, grp in pdf.groupby("gid", sort=False):
        top = grp.loc[grp["pts_num"].idxmax()]
        if top["pts_num"] < 0:
            continue

        pname = ""
        if full_col and pd.notna(top.get(full_col)) and str(top.get(full_col)).strip():
            pname = str(top.get(full_col)).strip()
        else:
            fn = str(top.get(fn_col) or "").strip() if fn_col else ""
            ln = str(top.get(ln_col) or "").strip() if ln_col else ""
            pname = f"{fn} {ln}".strip()
        if not pname:
            pname = "N/A"

        leaders[gid] = {
            "player": pname,
            "pts": int(float(top.get(pts_col) or 0)),
            "reb": int(float(top.get(reb_col) or 0)) if reb_col else 0,
            "ast": int(float(top.get(ast_col) or 0)) if ast_col else 0,
            "stl": int(float(top.get(stl_col) or 0)) if stl_col else 0,
            "blk": int(float(top.get(blk_col) or 0)) if blk_col else 0,
        }
    return leaders


def extract_2026_27_rows(parquet_path: str) -> pd.DataFrame:
    pf = pq.ParquetFile(parquet_path)
    available_cols = set(pf.schema_arrow.names)

    wanted_cols = [
        "gameId",
        "gameDateTimeEst",
        "gameDateTimeEst_g",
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
        "playerName",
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
        if sub.empty or "gameId" not in sub.columns:
            continue

        gid_s = sub["gameId"].apply(norm_game_id)
        m = gid_s.str.startswith("226")
        if m.any():
            filtered = sub.loc[m].copy()
            filtered["gameId_str"] = gid_s.loc[m]
            chunks.append(filtered)

        del sub, gid_s

    if not chunks:
        return pd.DataFrame()

    out = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    return out


def build_2026_27(parquet_path: str, games_csv_path: str, player_csv_path: str, out_gz_path: str) -> None:
    existing = load_existing_gz(out_gz_path)

    bad_ids = {
        gid for gid, ginfo in existing["games"].items()
        if "AWY @ HME" in str(ginfo.get("m", ""))
        or "NAN" in str(ginfo.get("m", "")).upper()
        or ginfo.get("st", {}).get("player") == "N/A"
    }
    if bad_ids:
        for gid in bad_ids:
            existing["games"].pop(gid, None)
        existing["moments"] = [m for m in existing["moments"] if m.get("g") not in bad_ids]

    existing_game_ids = set(existing["games"].keys())
    games_meta = load_games_meta(games_csv_path)
    player_leaders = load_player_leaders(player_csv_path)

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

        meta = games_meta.get(game_id, {})

        sh_valid = pd.to_numeric(gdf["scoreHome"], errors="coerce").dropna() if "scoreHome" in gdf.columns else pd.Series(dtype=float)
        sa_valid = pd.to_numeric(gdf["scoreAway"], errors="coerce").dropna() if "scoreAway" in gdf.columns else pd.Series(dtype=float)
        if not sh_valid.empty and not sa_valid.empty:
            home_final_i = int(float(sh_valid.iloc[-1]))
            away_final_i = int(float(sa_valid.iloc[-1]))
        elif pd.notna(meta.get("home_score")) and pd.notna(meta.get("away_score")):
            home_final_i = int(float(meta["home_score"]))
            away_final_i = int(float(meta["away_score"]))
        else:
            continue

        home_tri = meta.get("home_tri") or ""
        away_tri = meta.get("away_tri") or ""

        if (not home_tri or not away_tri) and "location" in gdf.columns and "teamTricode" in gdf.columns:
            for r in gdf.itertuples(index=False):
                loc = str(getattr(r, "location", "") or "").lower().strip()
                tri = to_tricode(getattr(r, "teamTricode", None))
                if tri in TEAM_NICKNAMES:
                    if loc == "h" and not home_tri:
                        home_tri = tri
                    elif loc == "v" and not away_tri:
                        away_tri = tri
                if home_tri and away_tri:
                    break

        if (not home_tri or not away_tri) and "teamTricode" in gdf.columns:
            tris = [to_tricode(x) for x in gdf["teamTricode"].dropna().unique()]
            tris = [t for t in dict.fromkeys(tris) if t in TEAM_NICKNAMES]
            if len(tris) >= 2:
                if not home_tri:
                    home_tri = tris[0]
                if not away_tri:
                    away_tri = tris[1] if tris[1] != home_tri else tris[0]

        if not away_tri:
            away_tri = to_tricode(first_row.get("opponentteamName")) or "AWY"
        if not home_tri:
            home_tri = to_tricode(first_row.get("playerteamName")) or "HME"

        away_disp = meta.get("away_disp") or format_team_display(away_tri)
        home_disp = meta.get("home_disp") or format_team_display(home_tri)

        dt = meta.get("dt")
        if dt is None or pd.isna(dt):
            for dcol in ("gameDateTimeEst_g", "gameDateTimeEst"):
                if dcol in gdf.columns:
                    ds = pd.to_datetime(gdf[dcol], errors="coerce").dropna()
                    if not ds.empty:
                        dt = ds.iloc[0]
                        break
        if dt is None or pd.isna(dt):
            dt = pd.Timestamp("2026-10-20")

        matchup_str = f"{away_disp} @ {home_disp}"
        date_str = dt.strftime("%-d %b %Y") if os.name != "nt" else dt.strftime("%#d %b %Y")
        final_score_str = f"{away_final_i} - {home_final_i}"

        if game_id in player_leaders:
            st_obj = player_leaders[game_id]
        else:
            st_player = "N/A"
            st_pts = st_reb = st_ast = st_stl = st_blk = 0
            name_col = "playerFullName" if "playerFullName" in gdf.columns else ("playerName" if "playerName" in gdf.columns else None)
            if name_col and "pointsTotal" in gdf.columns:
                pts_all = pd.to_numeric(gdf["pointsTotal"], errors="coerce").dropna()
                if not pts_all.empty:
                    top_r = gdf.loc[pts_all.idxmax()]
                    p_val = top_r.get(name_col)
                    if pd.notna(p_val) and str(p_val).strip():
                        st_player = str(p_val).strip()
                        st_pts = int(float(top_r.get("pointsTotal") or 0))
                        st_reb = int(float(top_r.get("reboundTotal") or 0))
                        st_ast = int(float(top_r.get("assistTotal") or 0))
                        st_stl = int(float(top_r.get("stealTotal") or 0))
                        st_blk = int(float(top_r.get("blockTotal") or 0))
            st_obj = {
                "player": st_player,
                "pts": st_pts,
                "reb": st_reb,
                "ast": st_ast,
                "stl": st_stl,
                "blk": st_blk,
            }

        existing["games"][game_id] = {
            "m": matchup_str,
            "y": int(dt.year),
            "d": date_str,
            "fs": final_score_str,
            "st": st_obj,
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
    games_file = os.environ.get("GAMES_CSV_PATH", "Games.csv")
    player_file = os.environ.get("PLAYER_CSV_PATH", "PlayerStatistics.csv")
    output_file = os.environ.get("OUT_GZ_PATH", "nba_2026_27.json.gz")
    build_2026_27(parquet_file, games_file, player_file, output_file)
