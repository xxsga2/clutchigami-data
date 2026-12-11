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
    "atlanta": "ATL", "boston": "BOS", "charlotte": "CHA", "chicago": "CHI",
    "cleveland": "CLE", "dallas": "DAL", "denver": "DEN", "detroit": "DET",
    "houston": "HOU", "indiana": "IND", "memphis": "MEM", "miami": "MIA",
    "milwaukee": "MIL", "minnesota": "MIN", "orlando": "ORL",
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
    s = str(tri_or_name).strip()
    return s if s and s.lower() != "nan" else "Unknown"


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
        away_name = str(r.get("awayteamName") or "").strip()
        home_name = str(r.get("hometeamName") or "").strip()
        away_tri = to_tricode(away_name)
        home_tri = to_tricode(home_name)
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
    desired = [
        "gameId", "firstName", "lastName",
        "points", "reboundsTotal", "assists", "steals", "blocks",
    ]
    read_cols = [c for c in desired if c in header]
    if "gameId" not in read_cols or "points" not in read_cols:
        return leaders

    chunks = []
    for chunk in pd.read_csv(player_csv_path, usecols=read_cols, chunksize=200_000, low_memory=False):
        chunk["gid"] = chunk["gameId"].apply(norm_game_id)
        sub = chunk[chunk["gid"].str.startswith("226")].copy()
        if not sub.empty:
            chunks.append(sub)

    if not chunks:
        return leaders

    pdf = pd.concat(chunks, ignore_index=True)
    pdf["pts_num"] = pd.to_numeric(pdf["points"], errors="coerce").fillna(-1)

    for gid, grp in pdf.groupby("gid", sort=False):
        top = grp.loc[grp["pts_num"].idxmax()]
        if top["pts_num"] < 0:
            continue

        fn = str(top.get("firstName") or "").strip()
        ln = str(top.get("lastName") or "").strip()
        if fn.lower() == "nan":
            fn = ""
        if ln.lower() == "nan":
            ln = ""
        pname = f"{fn} {ln}".strip() or "N/A"

        leaders[gid] = {
            "player": pname,
            "pts": int(float(top.get("points") or 0)),
            "reb": int(float(top.get("reboundsTotal") or 0)),
            "ast": int(float(top.get("assists") or 0)),
            "stl": int(float(top.get("steals") or 0)),
            "blk": int(float(top.get("blocks") or 0)),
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

    old_226_ids = {gid for gid in existing["games"].keys() if str(gid).startswith("226")}
    if old_226_ids:
        for gid in old_226_ids:
            existing["games"].pop(gid, None)
        existing["moments"] = [m for m in existing["moments"] if m.get("g") not in old_226_ids]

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

        # Kronolojik sıralama için period -> orderNumber -> actionNumber (numeric)
        gdf = gdf.copy()
        for sc in ["period", "orderNumber", "actionNumber"]:
            if sc in gdf.columns:
                gdf[f"_{sc}_num"] = pd.to_numeric(gdf[sc], errors="coerce")
        sort_cols = [f"_{sc}_num" for sc in ["period", "orderNumber", "actionNumber"] if f"_{sc}_num" in gdf.columns]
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

        # Skor sütunlarını ileri doldur (ffill) ki skorsuz aksiyon satırları da güncel skoru bilsin
        gdf["sh_ff"] = pd.to_numeric(gdf["scoreHome"], errors="coerce").ffill().fillna(0)
        gdf["sa_ff"] = pd.to_numeric(gdf["scoreAway"], errors="coerce").ffill().fillna(0)

        pbp_h_last = int(float(gdf["sh_ff"].iloc[-1]))
        pbp_a_last = int(float(gdf["sa_ff"].iloc[-1]))

        if pd.notna(meta.get("home_score")) and pd.notna(meta.get("away_score")):
            home_final_i = int(float(meta["home_score"]))
            away_final_i = int(float(meta["away_score"]))
        else:
            home_final_i = pbp_h_last
            away_final_i = pbp_a_last

        home_tri = meta.get("home_tri") or ""
        away_tri = meta.get("away_tri") or ""
        away_disp = meta.get("away_disp") or ""
        home_disp = meta.get("home_disp") or ""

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

        if not away_disp:
            away_disp = format_team_display(away_tri or "AWY")
        if not home_disp:
            home_disp = format_team_display(home_tri or "HME")
        if not away_tri:
            away_tri = to_tricode(away_disp) or "AWY"
        if not home_tri:
            home_tri = to_tricode(home_disp) or "HME"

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

        # Hangi sütun home, hangisi away? location == 'h' sayı attığında hangisi artıyorsa o home'dur!
        swap_scores = False
        if "location" in gdf.columns:
            sh_diff = gdf["sh_ff"].diff().fillna(0)
            sa_diff = gdf["sa_ff"].diff().fillna(0)
            loc_s = gdf["location"].astype(str).str.lower().str.strip()
            h_inc_sh = (sh_diff[loc_s == "h"] > 0).sum()
            h_inc_sa = (sa_diff[loc_s == "h"] > 0).sum()
            if h_inc_sa > h_inc_sh:
                swap_scores = True
        if not swap_scores and pbp_h_last == away_final_i and pbp_a_last == home_final_i and away_final_i != home_final_i:
            swap_scores = True

        # Jazz @ Lakers 10 Dec maçı için debug log
        if away_tri == "UTA" and home_tri == "LAL" and "10 Dec 2026" in date_str:
            q4_dbg = gdf[periods == 4].tail(8)[["clock", "sh_ff", "sa_ff", "location", "description"]]
            print("DEBUG_UTA_LAL_SWAP:", swap_scores, "FINAL:", final_score_str, flush=True)
            print("DEBUG_UTA_LAL_TAIL:", q4_dbg.to_dict(orient="records"), flush=True)

        st_obj = player_leaders.get(game_id) or {
            "player": "N/A",
            "pts": 0,
            "reb": 0,
            "ast": 0,
            "stl": 0,
            "blk": 0,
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
            raw_h = getattr(r, "sh_ff", 0)
            raw_a = getattr(r, "sa_ff", 0)
            if swap_scores:
                sa_i = int(float(raw_h))
                sh_i = int(float(raw_a))
            else:
                sh_i = int(float(raw_h))
                sa_i = int(float(raw_a))

            diff = abs(sh_i - sa_i)

            if sa_i < sh_i:
                trailing_tri = away_tri
                trailing_won = away_final_i > home_final_i
            elif sh_i < sa_i:
                trailing_tri = home_tri
                trailing_won = home_final_i > away_final_i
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
