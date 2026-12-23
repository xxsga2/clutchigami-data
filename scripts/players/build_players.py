"""Build the player files behind Clutch Performers from the Kaggle NBA source.

    python scripts/build_players.py <folder with PlayByPlay.parquet, PlayerStatistics.csv, Games.csv> [--all-games] [--only 26,25] [--reuse-shards] [--extra <folder with pbp<year>.csv>]

Source license: the Kaggle dataset (eoinamoore/historical-nba-data-and-player-box-scores) is listed as
CC0 Public Domain, "thanks to NBA.com for the underlying data". Read-only on the source.

Writes to scripts/out/players/ (gitignored; the dev server serves it at /player-data):

  players_<season>.json.gz  (v2)
    cstats  [[id, team, 2|4, games, *clutch-time stats (14), *games verified per group (7)]]
    stats   [[id, team, 2|4, games, min, *full (14), *Q4 (14), *Q4 games verified per group (7), plus-minus,
              games with recorded minutes]]  season totals (the last number is the MIN and +/- denominator)
    names   {personId: "First Last"}
    rosters {team code: [personId]}            everyone who played for that team that season
    games   {gameId: {p}}                      only games whose winner trailed in Q4 (--all-games: every game)
            p: [[text hash, scorer id, assist id]]   made Q4 baskets, keyed by the archive's play text
    clutch  [[id, team, game type digit, games, pts, fgm, fga, ftm, fta, 3pm, 3pa]]
            NBA clutch time: last 5:00 of Q4 or OT, margin within 5 before the play
    assists [matched, total]

  box_<season>.json.gz  (v1), same games as above
    cols    ["pts","fgm","fga","tpm","tpa","ftm","fta","oreb","dreb","ast","stl","blk","tov","pf"]
    games   {gameId: [[id, side (0 away / 1 home), min, plus-minus, *full game (14), *Q4 only (14)]]}
    verified {stat group: [games verified, games]}

Full-game lines are the box score itself (PlayerStatistics.csv). Q4 lines are derived from the play-by-play
(period 4, regulation) and checked per game: a stat group (shooting, rebounds, assists, steals, blocks,
turnovers, fouls) is kept only when the same derivation over the whole game reproduces every player's box
score line; otherwise that group's Q4 values are -1 (not available) for the game. The play-by-play has no
steal or block events before 2019-20, so Q4 steals and blocks are -1 for those seasons.

personId is the NBA's own id, so it is the same across seasons and teams.
"""
from __future__ import annotations

import collections
import gzip
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build_minutes import board, read_second, repair_feed, solve_team, with_second, wrong_side

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "players"
SHARDS = ROOT / ".cache" / "pbp_shards"
STL_N_RE = re.compile(r"\((\d+) STL\)")
BLK_N_RE = re.compile(r"\((\d+) BLK\)")
FOUL_NO_RE = re.compile(r"\(P(\d+)[.)]|\((\d+) PF\)")
TECH_RE = re.compile(r"\bT\.FOUL|technical", re.I)
AST_RE = re.compile(r"\(([^()]+?)\s+\d+\s+AST\)")
OFF_RE = re.compile(r"\(Off:(\d+)\s+Def:(\d+)\)")
TEAM_ID_MIN = 1_600_000_000
# Play-text spellings that are not the box score's surname.
ALIASES = {"nene": "nene", "yao": "yao ming", "marc morris": "marcus morris", "mark morris": "markieff morris"}

STATS = ["pts", "fgm", "fga", "tpm", "tpa", "ftm", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf"]
PTS, FGM, FGA, TPM, TPA, FTM, FTA, OREB, DREB, AST, STL, BLK, TOV, PF = range(14)
GROUPS = {
    "shooting": [PTS, FGM, FGA, TPM, TPA, FTM, FTA],
    "rebounds": [OREB, DREB],
    "assists": [AST],
    "steals": [STL],
    "blocks": [BLK],
    "turnovers": [TOV],
    "fouls": [PF],
}
# "heave" events (2026-27) are end-of-period heaves the box score does not count as attempts.
FG_TYPES = {"made shot", "missed shot", "2pt", "3pt"}
FT_TYPES = {"free throw", "freethrow"}
BOX_COLS = ["points", "fieldGoalsMade", "fieldGoalsAttempted", "threePointersMade", "threePointersAttempted",
            "freeThrowsMade", "freeThrowsAttempted", "reboundsOffensive", "reboundsDefensive", "assists",
            "steals", "blocks", "turnovers", "foulsPersonal"]
SHARD_COLS = ["g", "period", "clock", "actionType", "subType", "description", "personId", "teamId", "teamTricode",
              "assistPersonId", "stealPersonId", "blockPersonId", "shotResult", "scoreHome", "scoreAway",
              "orderNumber", "actionNumber"]
STR_COLS = ["g", "clock", "actionType", "subType", "description", "teamTricode", "shotResult"]


def norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(c))
    return s.lower().replace(".", "").replace("'", "").replace("’", "").strip()


SUFFIX_RE = re.compile(r"\s+(jr|sr|ii|iii|iv|v)$")


def name_parts(first: str, last: str) -> tuple[str, str]:
    """(first, surname) as the play text writes them: no accents, dots or Jr / Sr / III suffix."""
    return norm(first), SUFFIX_RE.sub("", norm(last))


def fnv(text: str) -> int:
    """FNV-1a over UTF-16 code units (same as textHash in src/data/playerData.ts)."""
    h = 0x811C9DC5
    b = text.encode("utf-16-le")
    for i in range(0, len(b), 2):
        h = ((h ^ (b[i] | (b[i + 1] << 8))) * 0x01000193) & 0xFFFFFFFF
    return h


def season_id(yy: int) -> str:
    start = 1900 + yy if yy >= 96 else 2000 + yy
    return f"{start}_{(start + 1) % 100:02d}"


def appeared(r) -> bool:
    """Whether a box-score row is a real appearance. Recorded minutes, or (the source writes 0 for a stint under a
    minute, and leaves the minutes of some games empty) any counted stat or a plus-minus other than 0, which only a
    player who was on the floor can have. A row with none of them cannot be told from a DNP and is left out."""
    return r.numMinutes > 0 or int(r.plusMinusPoints) != 0 or any(int(getattr(r, c)) != 0 for c in BOX_COLS)


def plus_minus_games(sb: pd.DataFrame, games: pd.DataFrame) -> set[str]:
    """Games with a usable box-score +/-: recorded minutes, or (minutes missing in the source) every side adds up to 5 x its margin."""
    ok = set(sb.loc[sb["numMinutes"] > 0, "g"])
    for g, d in sb[~sb["g"].isin(ok)].groupby("g"):
        margin = float(games.at[g, "homeScore"]) - float(games.at[g, "awayScore"]) if g in games.index else 0.0
        if margin and all(d.loc[d["home"] == s, "plusMinusPoints"].sum() == 5 * margin * (1 if s == 1 else -1) for s in (0, 1)):
            ok.add(g)
    return ok


def fill_minutes(sb: pd.DataFrame, sp: pd.DataFrame, games: pd.DataFrame) -> None:
    """Minutes of the games the source left without any (five in 2026-27), read from the substitutions in the play-by-play.
    A side is filled only when one single lineup history fits and it reproduces every player's box-score +/-."""
    for g in sorted(set(sb["g"]) - set(sb.loc[sb["numMinutes"] > 0, "g"])):
        gp = sp[sp["g"] == g].sort_values(["orderNumber", "actionNumber"], kind="stable")
        if gp.empty or g not in games.index or g not in plus_minus_games(sb[sb["g"] == g], games):
            continue
        bx = sb[sb["g"] == g].rename(columns={"numMinutes": "min", "plusMinusPoints": "pm"})
        bx["starter"] = bx["startingPosition"].fillna("").astype(str).str.strip().str.len() > 0
        teams = (int(games.at[g, "hometeamId"]), int(games.at[g, "awayteamId"]))
        for t in teams:
            res = solve_team(gp, bx, t, teams)
            if isinstance(res, str):
                print(f"  {g}: no minutes in the source and not readable for team {t} ({res})", flush=True)
                continue
            got = {p: v[0] / 60 for p, v in res[0].items()}
            m = (sb["g"] == g) & (sb["tid"] == t)
            sb.loc[m, "numMinutes"] = sb.loc[m, "personId"].astype(int).map(got).fillna(0.0)
            print(f"  {g}: minutes of team {t} read from the play-by-play, every +/- reproduced", flush=True)


def full_names(box: pd.DataFrame) -> dict[int, str]:
    """personId -> newest full name, only for ids whose first name is cut off in part of the source: it then starts with a
    lower-case letter ("ga Bitadze") while other rows of the same id carry the whole name ("Goga Bitadze")."""
    first = box["firstName"].fillna("").astype(str)
    cut = set(box.loc[first.str[:1].str.islower(), "personId"].astype(int))
    whole = box[box["personId"].isin(cut) & first.str[:1].str.isupper()].sort_values("gameDateTimeEst")
    return {int(r.personId): f"{r.firstName} {r.lastName}".strip() for r in whole.itertuples(index=False)}


def gid_of(col: pd.Series) -> pd.Series:
    return col.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)


def num(col: pd.Series) -> pd.Series:
    return pd.to_numeric(col, errors="coerce")


def seconds(col: pd.Series) -> pd.Series:
    m = col.astype(str).str.extract(r"^(?:PT)?(\d+)[M:](\d+(?:\.\d+)?)S?$")
    return num(m[0]).fillna(0) * 60 + num(m[1]).fillna(0)


def clutch_rows(gp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(in NBA clutch time?, home score before, away score before) for every row. Before 2017-18 the feed writes 0-0 on every
    row that does not change the score, so "no score on this row" must never be read as a tie."""
    per, sec = gp["period"].to_numpy(dtype=float), seconds(gp["clock"]).to_numpy()
    bh, ba, _, _ = board(per, sec, gp["scoreHome"].to_numpy(dtype=float), gp["scoreAway"].to_numpy(dtype=float))
    return (per >= 4) & (sec <= 300) & (np.abs(bh - ba) <= 5), bh, ba


def shard_pbp(path: Path, only: set[str]) -> list[str]:
    """One pass over the play-by-play: a small parquet per season (all periods) in scripts/.cache. With `only`
    (season codes such as 26), just those seasons are rewritten and the other shards are kept. The old shards go only
    after the whole source was read, so a cut-off download never leaves half a season behind."""
    SHARDS.mkdir(parents=True, exist_ok=True)
    source = pq.ParquetFile(path)
    for f in SHARDS.glob("*.tmp"):
        f.unlink()
    schema = pa.schema([(c, pa.string() if c in STR_COLS else pa.float64()) for c in SHARD_COLS])
    writers: dict[str, pq.ParquetWriter] = {}
    want = ["gameId", "period", "clock", "actionType", "subType", "description", "personId", "teamId", "teamTricode",
            "assistPersonId", "stealPersonId", "blockPersonId", "shotResult", "scoreHome", "scoreAway",
            "orderNumber", "actionNumber"]
    for batch in source.iter_batches(batch_size=500_000, columns=want):
        d = batch.to_pandas()
        d["g"] = gid_of(d.pop("gameId"))
        d = d[d["g"].str[0].isin(list("2456"))]
        if d.empty:
            continue
        for c in SHARD_COLS:
            d[c] = d[c].fillna("").astype(str) if c in STR_COLS else num(d[c]).astype("float64")
        for yy, part in d.groupby(d["g"].str[1:3]):
            if season_id(int(yy)) < "1996_97" or (only and yy not in only):
                continue
            if yy not in writers:
                writers[yy] = pq.ParquetWriter(SHARDS / f"{yy}.tmp", schema)
            writers[yy].write_table(pa.Table.from_pandas(part[SHARD_COLS], schema=schema, preserve_index=False))
    for w in writers.values():
        w.close()
    for f in SHARDS.glob("*.parquet"):
        if not only or f.stem in only:
            f.unlink()
    for yy in writers:
        (SHARDS / f"{yy}.tmp").replace(SHARDS / f"{yy}.parquet")
    return sorted((f.stem for f in SHARDS.glob("*.parquet")), key=lambda y: season_id(int(y)))


# Team id -> code of the current 30 franchises, read from the 2025-26 play-by-play (one code per id). The 2026-27 feed carries
# no team id or code on its rows, so its team codes came only from earlier seasons' shards; a clean machine that shards
# just the live season (the data repo's daily job, --only 26) has none. Used only for ids the season and the earlier
# shards leave unresolved, so completed seasons (their own codes: NJN, SEA, VAN ...) are unchanged.
CURRENT_TEAM_TRI = {
    1610612737: "ATL", 1610612738: "BOS", 1610612739: "CLE", 1610612740: "NOP", 1610612741: "CHI", 1610612742: "DAL",
    1610612743: "DEN", 1610612744: "GSW", 1610612745: "HOU", 1610612746: "LAC", 1610612747: "LAL", 1610612748: "MIA",
    1610612749: "MIL", 1610612750: "MIN", 1610612751: "BKN", 1610612752: "NYK", 1610612753: "ORL", 1610612754: "IND",
    1610612755: "PHI", 1610612756: "PHX", 1610612757: "POR", 1610612758: "SAC", 1610612759: "SAS", 1610612760: "OKC",
    1610612761: "TOR", 1610612762: "UTA", 1610612763: "MEM", 1610612764: "WAS", 1610612765: "DET", 1610612766: "CHA",
}


EXTRA_RE = re.compile(r"^\S.*\b(STEAL|BLOCK)\b \((\d+) (?:STL|BLK)\)\s*$")


def load_extra(folder: Path | None, yy: str) -> dict[str, pd.DataFrame]:
    """Steal and block rows of the second source (Kaggle szymonjwiak/nba-play-by-play-data-1997-2023, 2.2 GB, file pbp<season end year>.csv).
    The main feed has none of them before 2019-20 (and for part of 2019-20); this one lists every "<name> STEAL (n STL)" /
    "<name> BLOCK (n BLK)" row with the NBA person id. Rows are keyed by the same 8-digit game id."""
    if folder is None:
        return {}
    year = (1900 + int(yy) if int(yy) >= 96 else 2000 + int(yy)) + 1
    f = folder / f"pbp{year}.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f, usecols=["gameid", "period", "clock", "playerid", "desc", "team"], low_memory=False, dtype={"desc": str, "clock": str, "team": str})
    d = d[d["desc"].fillna("").map(lambda t: bool(EXTRA_RE.match(t)))]
    out: dict[str, pd.DataFrame] = {}
    for g, part in d.groupby(d["gameid"].astype(str).str[-8:].str.zfill(8)):
        kind = part["desc"].str.contains(r"\bSTEAL\b").map({True: "steal", False: "block"})
        rows = pd.DataFrame({c: ("" if c in STR_COLS else np.nan) for c in SHARD_COLS}, index=range(len(part)))
        rows["g"] = g
        rows["period"] = part["period"].astype(float).to_numpy()
        rows["clock"] = part["clock"].to_numpy()
        rows["actionType"] = kind.to_numpy()
        rows["description"] = part["desc"].to_numpy()
        rows["personId"] = pd.to_numeric(part["playerid"], errors="coerce").fillna(0).astype(float).to_numpy()
        rows["teamTricode"] = part["team"].fillna("").to_numpy()
        rows["teamId"] = 0.0
        out[g] = rows
    return out


def extra_rows(gp: pd.DataFrame, rows: pd.DataFrame | None):
    """Rows to append to a game (only the kind the main feed lacks) and their clutch-time flags (period >= 4, last 5:00,
    margin within 5 at that moment: the score state is the largest home / away score seen at or before it, so a feed that
    lists rows out of order cannot misplace it)."""
    if rows is None or rows.empty:
        return None, None
    at = gp["actionType"].str.lower()
    has = {"steal": bool((at == "steal").any() or (gp["stealPersonId"] > 0).any()),
           "block": bool((at == "block").any() or (gp["blockPersonId"] > 0).any())}
    rows = rows[~rows["actionType"].map(has)]
    if rows.empty:
        return None, None
    per = gp["period"].to_numpy()
    sec = seconds(gp["clock"]).to_numpy()
    h = gp["scoreHome"].to_numpy(dtype=float)
    a = gp["scoreAway"].to_numpy(dtype=float)
    ok = ~np.isnan(h) & ~np.isnan(a) & ((h + a) > 0)
    mask = []
    for p, s_ in zip(rows["period"].to_numpy(), seconds(rows["clock"]).to_numpy()):
        before = ok & ((per < p) | ((per == p) & (sec >= s_)))
        diff = abs((h[before].max() if before.any() else 0) - (a[before].max() if before.any() else 0))
        mask.append(bool(p >= 4 and s_ <= 300 and diff <= 5))
    return rows, np.array(mask, dtype=bool)


def valid_id(p: float) -> int:
    return int(p) if p == p and 0 < p < TEAM_ID_MIN else 0


def made_of(result: str, at: str, text: str) -> bool:
    if result == "Made":
        return True
    if result == "Missed":
        return False
    if at == "made shot":
        return True
    if at == "missed shot":
        return False
    return "PTS)" in text and not text.startswith("MISS")


def derive(gp: pd.DataFrame, g: str, team_of: dict, roster: list, clutch_mask=None):
    """Per player: full-game, Q4 and clutch-time lines from one game's plays; Q4 baskets keyed by play text.
    clutch_mask marks the plays inside NBA clutch time (last 5:00 of Q4 / OT, margin within 5 before the play)."""
    cl: dict[int, list] = collections.defaultdict(lambda: [0] * 14)
    inferred: set[tuple[int, str]] = set()
    stl: dict[int, dict] = {}
    blk: dict[int, dict] = {}
    full: dict[int, list] = collections.defaultdict(lambda: [0] * 14)
    q4: dict[int, list] = collections.defaultdict(lambda: [0] * 14)
    keyed: dict[int, tuple] = {}
    rebs: dict[int, list] = {}
    fouls: dict[int, dict] = {}
    has_steal_rows = bool((gp["actionType"].str.lower() == "steal").any())
    has_block_rows = bool((gp["actionType"].str.lower() == "block").any())
    ast_total = ast_matched = 0
    shot_names = None
    for ri, r in enumerate(gp[["period", "actionType", "subType", "description", "personId", "teamId", "assistPersonId",
                 "stealPersonId", "blockPersonId", "shotResult"]].itertuples(index=False)):
        at = r.actionType.lower()
        text = r.description.strip() if r.description.strip() else r.actionType.strip()
        pid = valid_id(r.personId)
        in_q4 = r.period == 4
        in_cl = bool(clutch_mask is not None and clutch_mask[ri])
        targets = ((full, q4) if in_q4 else (full,)) + ((cl,) if in_cl else ())

        def add(p: int, i: int, n: int = 1) -> None:
            if p:
                for t in targets:
                    t[p][i] += n

        if at in FG_TYPES and pid:
            made = made_of(r.shotResult, at, text)
            three = at == "3pt" or "3PT" in text.upper()
            add(pid, FGA)
            if three:
                add(pid, TPA)
            if made:
                add(pid, FGM)
                add(pid, PTS, 3 if three else 2)
                if three:
                    add(pid, TPM)
                ast = 0
                m = AST_RE.search(text)
                if m:
                    team = team_of.get((g, pid), 0)
                    if in_q4:
                        ast_total += 1
                    if r.assistPersonId == r.assistPersonId and r.assistPersonId > 0:
                        ast = int(r.assistPersonId)
                    else:
                        name = SUFFIX_RE.sub("", norm(m.group(1)))
                        name = ALIASES.get(name, name)
                        hit = {p for f, l, p, t in roster if t == team and (
                            name == l or name == f"{f} {l}".strip()
                            or (l and name.endswith(" " + l) and f.startswith(name[: -len(l) - 1].strip())))}
                        if not hit:
                            # Single-name players ("Nene"): the play text carries the first name.
                            hit = {p for f, l, p, t in roster if t == team and name == f}
                        if not hit:
                            # Renamed players (the box score has the new surname): the same name opens that
                            # player's own scoring and shooting plays in this game.
                            if shot_names is None:
                                shot_names = [(valid_id(x.personId), norm(re.sub(r"^MISS\s+", "", x.description.strip(), flags=re.I)))
                                              for x in gp.itertuples(index=False)
                                              if x.actionType.lower() in FG_TYPES | FT_TYPES and valid_id(x.personId)]
                            hit = {p for p, t in shot_names if team_of.get((g, p), 0) == team and t.startswith(name + " ")}
                        ast = hit.pop() if len(hit) == 1 else 0
                    if ast:
                        add(ast, AST)
                        if in_q4:
                            ast_matched += 1
                if in_q4:
                    h = fnv(text)
                    prev = keyed.get(h)
                    # Two plays with identical text but different players cannot be told apart: credit neither.
                    keyed[h] = (pid, ast) if prev is None or prev == (pid, ast) else (0, 0)
        elif at in FT_TYPES and pid:
            made = made_of(r.shotResult, at, text)
            add(pid, FTA)
            if made:
                add(pid, FTM)
                add(pid, PTS)
                if in_q4:
                    h = fnv(text)
                    prev = keyed.get(h)
                    keyed[h] = (pid, 0) if prev is None or prev == (pid, 0) else (0, 0)
        elif at == "rebound" and pid:
            m = OFF_RE.search(text)
            if m:
                # "(Off:o Def:d)" is the player's running total; events can be listed out of order, so they are
                # classified after the loop, sorted by o + d.
                rebs.setdefault(pid, []).append((int(m.group(1)) + int(m.group(2)), int(m.group(1)), in_q4, in_cl))
            else:
                add(pid, OREB if r.subType.lower().startswith("off") else DREB)
        elif at == "turnover" and pid:
            add(pid, TOV)
            sp = valid_id(r.stealPersonId)
            if sp:
                m = STL_N_RE.search(text)
                if m:
                    # The same steal can be in the feed twice (a steal row and the turnover that names the
                    # stealer): the running "(n STL)" count is the identity, so it is counted once.
                    stl.setdefault(sp, {})[int(m.group(1))] = (int(r.period), in_cl)
                elif not has_steal_rows:
                    add(sp, STL)
        elif at == "steal" and pid:
            m = STL_N_RE.search(text)
            if m:
                stl.setdefault(pid, {})[int(m.group(1))] = (int(r.period), in_cl)
            else:
                add(pid, STL)
        elif at == "block" and pid:
            m = BLK_N_RE.search(text)
            if m:
                blk.setdefault(pid, {})[int(m.group(1))] = (int(r.period), in_cl)
            else:
                add(pid, BLK)
        elif at == "foul" and pid:
            sub = r.subType.lower()
            if "technical" not in sub and not TECH_RE.search(text):
                add(pid, PF)
                m = FOUL_NO_RE.search(text)
                if m:
                    fouls.setdefault(pid, {})[int(m.group(1) or m.group(2))] = int(r.period)
        if at in FG_TYPES:
            bp = valid_id(r.blockPersonId)
            if bp:
                m = BLK_N_RE.search(text)
                if m:
                    blk.setdefault(bp, {})[int(m.group(1))] = (int(r.period), in_cl)
                elif not has_block_rows:
                    add(bp, BLK)
    # The play-by-play numbers each player's fouls (P1, P2 ...). A number with no event is a missing play: when
    # the fouls on both sides of it are in the same period, it happened in that period.
    # Steals and blocks carry the same running counts ("(n STL)", "(n BLK)") from 2019-20 on.
    for table, idx, grp in ((stl, STL, "steals"), (blk, BLK, "blocks")):
        for pid, nums in table.items():
            for n, (period, clutch_flag) in nums.items():
                full[pid][idx] += 1
                if period == 4:
                    q4[pid][idx] += 1
                if clutch_flag:
                    cl[pid][idx] += 1
            for n in range(1, max(nums)):
                if n in nums:
                    continue
                before = nums[n - 1][0] if n - 1 in nums else (1 if n == 1 else None)
                after = nums[n + 1][0] if n + 1 in nums else None
                if before is not None and before == after:
                    inferred.add((pid, grp))
                    full[pid][idx] += 1
                    if before == 4:
                        q4[pid][idx] += 1
    for pid, nums in fouls.items():
        for n in range(1, max(nums)):
            if n in nums:
                continue
            before = nums.get(n - 1, 1 if n == 1 else None)
            after = nums.get(n + 1)
            if before is not None and before == after:
                inferred.add((pid, "fouls"))
                full[pid][PF] += 1
                if before == 4:
                    q4[pid][PF] += 1
    for pid, evs in rebs.items():
        top = 0
        for _, off, was_q4, was_cl in sorted(evs):
            idx = OREB if off > top else DREB
            top = max(top, off)
            full[pid][idx] += 1
            if was_q4:
                q4[pid][idx] += 1
            if was_cl:
                cl[pid][idx] += 1
    # No steal / block events at all in the game's feed (every game before 2019-20): those groups are not
    # available, and a player with 0 in the box score must not read as a verified Q4 0.
    feeds = {
        "steals": has_steal_rows or bool((gp["stealPersonId"] > 0).any()),
        "blocks": has_block_rows or bool((gp["blockPersonId"] > 0).any()),
    }
    return full, q4, keyed, ast_total, ast_matched, feeds, cl, inferred


def build(src: Path, all_games: bool, only: set[str], reuse_shards: bool, extra: Path | None = None) -> None:
    print("reading box scores and games ...", flush=True)
    box = pd.read_csv(src / "PlayerStatistics.csv", low_memory=False,
                      usecols=["firstName", "lastName", "personId", "gameId", "gameDateTimeEst", "home", "numMinutes", "plusMinusPoints", "startingPosition"] + BOX_COLS)
    box["g"] = gid_of(box["gameId"])
    box = box[box["g"].str[0].isin(list("2456"))]
    for c in ["personId", "home", "numMinutes", "plusMinusPoints"] + BOX_COLS:
        box[c] = num(box[c]).fillna(0)
    whole_name = full_names(box)
    games = pd.read_csv(src / "Games.csv", low_memory=False)
    games["g"] = gid_of(games["gameId"])
    games = games.set_index("g")
    # Team of every box-score row from the home flag (playerteamId is empty in some seasons).
    hid, aid = box["g"].map(games["hometeamId"]), box["g"].map(games["awayteamId"])
    box["tid"] = num(hid.where(box["home"] == 1, aid)).fillna(0).astype(int)
    team_of = {(g, int(p)): int(t) for g, p, t in zip(box["g"], box["personId"], box["tid"])}

    print("sharding play-by-play by season ...", flush=True)
    if reuse_shards and SHARDS.exists():
        yys = sorted((f.stem for f in SHARDS.glob("*.parquet")), key=lambda y: season_id(int(y)))
    else:
        yys = shard_pbp(src / "PlayByPlay.parquet", only)

    OUT.mkdir(parents=True, exist_ok=True)
    last_tri: dict[int, str] = {}
    for yy in yys:
        if only and yy not in only:
            # Still needed for the team-code fallback of later seasons.
            seen_only = pd.read_parquet(SHARDS / f"{yy}.parquet", columns=["teamId", "teamTricode"])
            seen_only = seen_only[(seen_only["teamId"] > 0) & seen_only["teamTricode"].str.len().between(2, 3)]
            for k, v in seen_only.groupby("teamId")["teamTricode"].agg(lambda s: s.mode().iat[0]).items():
                last_tri[int(k)] = v
            continue
        season = season_id(int(yy))
        sb = box[box["g"].str[1:3] == yy].copy()
        sp = repair_feed(pd.read_parquet(SHARDS / f"{yy}.parquet").sort_values(["g", "period", "orderNumber", "actionNumber"], ignore_index=True))
        for (g, p), t in wrong_side(sb, sp, games).items():
            m = (sb["g"] == g) & (sb["personId"].astype(int) == p)
            sb.loc[m, "tid"], sb.loc[m, "home"] = t, int(t == int(games.at[g, "hometeamId"]))
            team_of[(g, p)] = t
        second = read_second(extra, yy)
        sp = with_second(sp, second).sort_values(["g", "period", "orderNumber", "actionNumber"], kind="stable")
        other = {} if second is None else {g: d.reset_index(drop=True) for g, d in second.groupby("g")}
        rescued = collections.Counter()
        fill_minutes(sb, sp, games)
        extra_by_game = load_extra(extra, yy)
        extra_games = [0, 0]  # games that got steal / block rows from the second source, rows added
        names = {}
        by_game: dict[str, list] = collections.defaultdict(list)
        for r in sb.itertuples(index=False):
            name = " ".join(x.strip() for x in (r.firstName, r.lastName) if isinstance(x, str) and x.strip())  # an empty name is NaN, not text
            names[int(r.personId)] = whole_name.get(int(r.personId), name) if name[:1].islower() else name
            by_game[r.g].append(r)
        # Sides whose minutes are known, and games whose +/- is complete (each side adds up to 5 x the margin): elsewhere
        # they are unknown, not 0.
        timed = set(zip(sb.loc[sb["numMinutes"] > 0, "g"], sb.loc[sb["numMinutes"] > 0, "tid"]))
        pm_ok = plus_minus_games(sb, games)

        seen = sp[(sp["teamId"] > 0) & sp["teamTricode"].str.len().between(2, 3)]
        tri_of = {int(k): v for k, v in seen.groupby("teamId")["teamTricode"].agg(lambda s: s.mode().iat[0]).items()}
        for k, v in last_tri.items():
            tri_of.setdefault(k, v)
        for k, v in CURRENT_TEAM_TRI.items():
            tri_of.setdefault(k, v)
        last_tri.update(tri_of)

        rosters: dict[str, set] = collections.defaultdict(set)
        for r in sb.itertuples(index=False):
            tri = tri_of.get(int(r.tid))
            if tri and appeared(r):
                rosters[tri].add(int(r.personId))

        play_games: dict[str, dict] = {}
        box_games: dict[str, list] = {}
        corrections: list = []
        verified = {k: [0, 0] for k in GROUPS}
        pv = {k: [0, 0] for k in GROUPS}
        stats = collections.defaultdict(lambda: [0] * 40)
        cstats = collections.defaultdict(lambda: [0] * 22)
        clutch = collections.defaultdict(lambda: [set(), 0, 0, 0, 0, 0, 0, 0])
        matched = total = 0

        for g, gp in sp.groupby("g", sort=False):
            if g not in games.index or g not in by_game:
                continue
            meta = games.loc[g]
            hs, as_ = float(meta["homeScore"]), float(meta["awayScore"])
            winner_sign = 1 if hs > as_ else -1
            rows = by_game[g]
            roster = [(*name_parts(r.firstName, r.lastName), int(r.personId), int(r.tid)) for r in rows]

            inj, inj_mask = extra_rows(gp, extra_by_game.get(g))
            n_orig = len(gp)
            if inj is not None:
                gp = pd.concat([gp, inj], ignore_index=True)
                extra_games[0] += 1
                extra_games[1] += len(inj)
            sh = gp["scoreHome"].ffill().fillna(0).to_numpy()
            sa = gp["scoreAway"].ffill().fillna(0).to_numpy()
            period = gp["period"].to_numpy()
            comeback = bool((((sh - sa) * winner_sign < 0) & (period == 4)).any())

            secs = seconds(gp["clock"]).to_numpy()
            cmask, bh, ba = clutch_rows(gp)
            if inj is not None:
                cmask[n_orig:] = inj_mask
            full, q4, keyed, a_total, a_matched, feeds, cl, inferred = derive(gp, g, team_of, roster, cmask)
            total += a_total
            matched += a_matched

            # NBA clutch time (last 5:00 of Q4 or OT, margin within 5 before the play).
            for i, r in enumerate(gp[["period", "actionType", "description", "personId", "shotResult"]].itertuples(index=False)):
                at = r.actionType.lower()
                if period[i] < 4 or secs[i] > 300 or (at not in FG_TYPES and at not in FT_TYPES):
                    continue
                pid = valid_id(r.personId)
                team = team_of.get((g, pid), 0)
                if not pid or abs(bh[i] - ba[i]) > 5 or team not in tri_of:
                    continue
                text = r.description.strip() or r.actionType.strip()
                made = made_of(r.shotResult, at, text)
                three = at == "3pt" or "3PT" in text.upper()
                c = clutch[(pid, tri_of[team], g[0])]
                c[0].add(g)
                if at in FT_TYPES:
                    c[4] += 1
                    c[3] += int(made)
                    c[1] += int(made)
                else:
                    c[2] += 1
                    c[5] += int(made)
                    c[1] += (3 if three else 2) if made else 0
                    c[6] += int(three)
                    c[7] += int(made and three)
            # c layout: [games, pts, fga, ftm, fta, fgm, tpa, tpm]

            # Verify each stat group's derivation against the box score, per player: a player's Q4 stats of a
            # group are kept when the same derivation over the whole game reproduces that player's box line. (A
            # play missing from the feed breaks only the players in it, not the whole game.) Game-level rates
            # (every player matching) are counted too, as the stricter view.
            boxed = {int(r.personId) for r in rows}

            # Where the main feed does not reproduce a player's box line, the second source is read the same way and held to the
            # same test: its Q4 / clutch values are taken only for a group whose whole-game read is exactly the box line.
            alt = None

            def agrees(read: dict, on: dict, r, idx: tuple, name: str) -> bool:
                line = read.get(int(r.personId), [0] * 14)
                return on.get(name, True) and all(int(getattr(r, BOX_COLS[i])) == line[i] for i in idx)

            if g in other and any(not agrees(full, feeds, r, idx, name) for r in rows for name, idx in GROUPS.items()):
                o = other[g]
                omask = clutch_rows(o)[0]
                f2, q2, _, _, _, on2, cl2, inf2 = derive(o, g, team_of, roster, omask)
                alt = (f2, q2, on2, cl2, inf2)
            game_ok = {name: True for name in GROUPS}
            kind = "4" if g[0] == "4" else "2"  # playoffs vs regular season (play-in and Cup count as regular)
            out_rows = []
            # Source corrections for the box score's shooting lines: when a team's box points differ from the final
            # score (Games.csv) but the same team's play-by-play derivation reproduces that final score, the players
            # whose derived shooting line differs from their box line are the source error. Use the derived line.
            # (When the box agrees with the play-by-play and only Games.csv differs, nothing is touched.)
            ovr: dict[int, list[int]] = {}
            try:
                final = (int(games.at[g, "homeScore"]), int(games.at[g, "awayScore"]))
            except (KeyError, ValueError, TypeError):
                final = None
            if final:
                # Games.csv itself is wrong when the baskets of both teams add up to the feed's own last score instead.
                read = tuple(sum(full.get(int(r.personId), [0] * 14)[0] for r in rows if int(r.home) == s) for s in (1, 0))
                shown = (int(np.nanmax(gp["scoreHome"])), int(np.nanmax(gp["scoreAway"])))
                if read == shown != final:
                    print(f"  {g}: final {final[0]}-{final[1]} in Games.csv, {shown[0]}-{shown[1]} by every basket", flush=True)
                    final = shown
                for side_flag, target in ((1, final[0]), (0, final[1])):
                    side_rows = [r for r in rows if int(r.home) == side_flag]
                    box_sum = sum(int(r.points) for r in side_rows)
                    der_sum = sum(full.get(int(r.personId), [0] * 14)[0] for r in side_rows)
                    if box_sum != target and der_sum == target:
                        for r in side_rows:
                            dd = full.get(int(r.personId), [0] * 14)
                            if any(int(getattr(r, BOX_COLS[i])) != dd[i] for i in range(7)):
                                ovr[int(r.personId)] = dd[:7]
                                corrections.append((g, int(r.personId), [int(getattr(r, BOX_COLS[i])) for i in range(7)], dd[:7]))
            for r in rows:
                pid = int(r.personId)
                d = full.get(pid, [0] * 14)
                bv = lambda i: ovr[pid][i] if pid in ovr and i < 7 else int(getattr(r, BOX_COLS[i]))  # noqa: E731
                ok = {name: feeds.get(name, True) and all(bv(i) == d[i] for i in idx) for name, idx in GROUPS.items()}
                q = list(q4.get(pid, [0] * 14))
                c_line = list(cl[pid]) if pid in cl else [0] * 14
                if alt:
                    for name, idx in GROUPS.items():
                        if not ok[name] and agrees(alt[0], alt[2], r, idx, name):
                            ok[name] = True
                            rescued[name] += 1
                            for i in idx:
                                q[i] = alt[1].get(pid, [0] * 14)[i]
                                c_line[i] = alt[3].get(pid, [0] * 14)[i]
                            inferred.discard((pid, name))
                            if (pid, name) in alt[4]:
                                inferred.add((pid, name))
                for name in GROUPS:
                    game_ok[name] = game_ok[name] and ok[name]
                # A row without recorded minutes still played when it carries any stat or a plus-minus (`appeared`):
                # drop it only when nothing says he was on the floor. Minutes stay unknown (-1), never estimated.
                unknown_min = r.numMinutes <= 0
                if not appeared(r):
                    continue
                keep_idx = {i for name, idx in GROUPS.items() if ok[name] for i in idx}
                full_line = [bv(i) for i in range(14)]
                q_line = [q[i] if i in keep_idx else -1 for i in range(14)]
                out_rows.append([pid, 1 if int(r.home) == 1 else 0, -1 if unknown_min else round(float(r.numMinutes)), int(r.plusMinusPoints) if g in pm_ok else -999, *full_line, *q_line])
                for j, name in enumerate(GROUPS):
                    pv[name][1] += 1
                    pv[name][0] += int(ok[name])
                tri = tri_of.get(int(r.tid))
                if tri and any(c_line):
                    # Clutch-time line: a group counts only when the whole-game read matched the box line (fouls
                    # also need no inferred foul, whose period inside Q4 is not known to the minute).
                    ck = {i for name, idx in GROUPS.items() if ok[name] and (pid, name) not in inferred for i in idx}
                    cs = cstats[(pid, tri, kind)]
                    cs[0] += 1
                    for i in range(14):
                        if i in ck:
                            cs[1 + i] += c_line[i]
                    for j, name in enumerate(GROUPS):
                        cs[15 + j] += int(ok[name] and (pid, name) not in inferred)
                if tri:
                    st = stats[(pid, tri, kind)]
                    st[0] += 1
                    if not unknown_min:
                        st[1] += float(r.numMinutes)
                    if g in pm_ok:
                        st[37] += int(r.plusMinusPoints)
                        st[39] += 1
                    if (g, r.tid) in timed:
                        st[38] += 1
                    for i in range(14):
                        st[2 + i] += full_line[i]
                        if i in keep_idx:
                            st[16 + i] += q[i]
                    for j, name in enumerate(GROUPS):
                        st[30 + j] += int(ok[name])
            for name in GROUPS:
                # A derived player with no box row is a mismatch too (game level only).
                ghost = any(p not in boxed and any(full[p][i] for i in GROUPS[name]) for p in full)
                verified[name][1] += 1
                verified[name][0] += int(game_ok[name] and not ghost)
            # Only comeback games carry their plays (they are what Clutch Performers matches by text) and,
            # without --all-games, their box lines.
            if comeback:
                play_games[g] = {"p": [[h, p, a] for h, (p, a) in keyed.items() if p]}
            if comeback or all_games:
                box_games[g] = out_rows

        # Games the play-by-play does not have at all (three in the archive: 20600975, 20700753 and the 2020 play-in game
        # 51900111): their box score is still a verified full-game line when each team's player points add up to the
        # final score. Every Q4 value is "not available" (-1) and no group counts as verified.
        in_pbp = set(sp["g"])
        for g, rows in by_game.items():
            if g in in_pbp or g not in games.index or not all_games:
                continue
            final = (float(games.at[g, "awayScore"]), float(games.at[g, "homeScore"]))
            if not all(final) or any(sum(int(r.points) for r in rows if int(r.home) == s) != final[s] for s in (0, 1)):
                continue
            kind = "4" if g[0] == "4" else "2"
            out_rows = []
            for r in rows:
                if not appeared(r):
                    continue
                pid, unknown_min = int(r.personId), r.numMinutes <= 0
                line = [int(getattr(r, c)) for c in BOX_COLS]
                out_rows.append([pid, 1 if int(r.home) == 1 else 0, -1 if unknown_min else round(float(r.numMinutes)), int(r.plusMinusPoints) if g in pm_ok else -999, *line, *[-1] * 14])
                for name in GROUPS:
                    pv[name][1] += 1
                tri = tri_of.get(int(r.tid))
                if tri:
                    st = stats[(pid, tri, kind)]
                    st[0] += 1
                    if (g, r.tid) in timed:
                        st[1] += max(float(r.numMinutes), 0.0)
                        st[38] += 1
                    if g in pm_ok:
                        st[37] += int(r.plusMinusPoints)
                        st[39] += 1
                    for i in range(14):
                        st[2 + i] += line[i]
            for name in GROUPS:
                verified[name][1] += 1
            box_games[g] = out_rows
            print(f"  {g}: no play-by-play, full-game box score only", flush=True)

        for c_g, c_p, c_box, c_der in corrections:
            print(f"  source correction {c_g} player {c_p}: box {c_box} -> play-by-play {c_der}", flush=True)
        used = {pid for ids in rosters.values() for pid in ids}
        players = {
            "v": 2,
            "names": {str(p): n for p, n in names.items() if p in used},
            "rosters": {t: sorted(v) for t, v in sorted(rosters.items())},
            "games": play_games,
            "clutch": [[p, t, k, len(c[0]), c[1], c[5], c[2], c[3], c[4], c[7], c[6]] for (p, t, k), c in sorted(clutch.items())],
            "assists": [matched, total],
            # Season totals per player, team and game type (2 regular season incl. play-in / Cup, 4 playoffs):
            # [id, team, type, games, minutes, full game x14, Q4 x14 (summed over games whose group verified),
            #  games verified per group x7 (shooting, rebounds, assists, steals, blocks, turnovers, fouls), plus-minus,
            #  games with known minutes, games with a complete +/- (MIN and +/- per game divide by these)]
            "stats": [[p, t, k, st[0], round(st[1]), *st[2:16], *st[16:30], *st[30:37], st[37], st[38], st[39]] for (p, t, k), st in sorted(stats.items())],
            # NBA clutch time, same keys: [id, team, type, games with a recorded clutch play, 14 stats, 7 verified-group games]
            "cstats": [[p, t, k, c[0], *c[1:15], *c[15:22]] for (p, t, k), c in sorted(cstats.items())],
        }
        boxes = {"v": 1, "cols": STATS, "games": box_games, "verified": verified, "verifiedPlayers": pv}
        for name, data in (("players", players), ("box", boxes)):
            path = OUT / f"{name}_{season}.json.gz"
            with gzip.open(path, "wt", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        sizes = "/".join(f"{(OUT / f'{n}_{season}.json.gz').stat().st_size // 1024}" for n in ("players", "box"))
        ver = " ".join(f"{k[:3]} {100 * pv[k][0] / max(pv[k][1], 1):.1f}/{100 * v[0] / max(v[1], 1):.1f}" for k, v in verified.items())
        if rescued:
            print(f"  second source: player-games verified that the main feed does not reproduce: {dict(rescued)}", flush=True)
        if extra:
            print(f"  second source: steal / block rows added to {extra_games[0]} games ({extra_games[1]} rows)", flush=True)
        print(f"{season}: {len(box_games)} games, {len(players['names'])} players, assists {matched}/{total}, "
              f"{sizes} KB | Q4 verified (player-games % / games %): {ver}", flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    only: set[str] = set()
    if "--only" in argv:
        i = argv.index("--only")
        only = set(argv[i + 1].split(","))
        del argv[i : i + 2]
    extra = None
    if "--extra" in argv:
        i = argv.index("--extra")
        extra = Path(argv[i + 1])
        del argv[i : i + 2]
        if not any(extra.glob("pbp*.csv")):
            sys.exit(f"--extra {extra}: no pbp<year>.csv there; nothing written")
    elif only != {"26"}:
        print("WARNING: no --extra: completed seasons lose the steals and blocks that only the second source has", flush=True)
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    build(Path(args[0]), "--all-games" in argv, only, "--reuse-shards" in argv, extra)
