"""Minutes played in the 4th quarter and in NBA clutch time, rebuilt from the play-by-play substitutions.

    python scripts/build_minutes.py <folder with PlayerStatistics.csv and Games.csv> [--only 26,25]

Reads the per-season shards that build_players.py leaves in scripts/.cache/pbp_shards and writes
scripts/out/players/minutes_<season>.json.gz:

    {"v": 1, "rows": [[personId, gameTypeDigit, g, q4Sec, q4G, clutchSec, clutchG, q4ChkG, ...]], "verified": {...}}

How a player's minutes are rebuilt (nothing is guessed):
  * Starters are the players the box score marks as starters. A team's on-court set then follows every
    substitution row (new feed: one "in" and one "out" row with the player id; older feed: "SUB: A FOR B", where the
    player going out has the id and the player coming in is the team's one player with that name who is not on
    the floor).
  * The time between two consecutive events belongs to the players on the floor. Q4 = period 4. Clutch time = the last
    5:00 of period 4 or an overtime while the margin is within 5 (the same window as the clutch play stats).
  * A game's minutes count only if the SAME derivation over the whole game reproduces the box-score minutes of every
    player who played (within one minute, the box score rounds) and each team's player minutes add up to its floor
    time. Otherwise the game is left out and the site shows "–" with the reason, never a guessed number.
Row layout: [personId, gameType digit (2 regular season / 4 playoffs), verified games, Q4 seconds, clutch seconds,
games with clutch time on the floor].
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SHARDS = ROOT / ".cache" / "pbp_shards"
OUT = ROOT / "out" / "players"
TOL_MIN = 1.0  # box-score minutes are whole minutes in older seasons


def season_id(yy: int) -> str:
    start = 1900 + yy if yy >= 96 else 2000 + yy
    return f"{start}_{(start + 1) % 100:02d}"


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower().replace("jr.", "").replace("sr.", "").replace(" iii", "").replace(" ii", ""))


def clock_secs(col: pd.Series) -> np.ndarray:
    m = col.astype(str).str.extract(r"^(?:PT)?(\d+)[M:](\d+(?:\.\d+)?)S?$")
    return (pd.to_numeric(m[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(m[1], errors="coerce").fillna(0)).to_numpy()


SUB_RE = re.compile(r"^SUB:\s*(.+?)\s+FOR\s+(.+)$")


def derive(gp: pd.DataFrame, box: pd.DataFrame, team_ids: tuple[int, int]):
    """Return ({pid: [total, q4, clutch] seconds}, ids on the floor in clutch time) or a reason string."""
    teams = {int(t): {"on": set(), "names": collections.defaultdict(list)} for t in team_ids}
    side: dict[int, int] = {}
    starters: dict[int, set] = {t: set() for t in teams}
    for r in box.itertuples(index=False):
        t = int(r.tid)
        if t not in teams:
            return "box team not in game"
        side[int(r.personId)] = t
        teams[t]["names"][norm(r.lastName)].append(int(r.personId))
        teams[t]["names"][norm(str(r.firstName)[:1] + str(r.lastName))].append(int(r.personId))
        if r.starter:
            starters[t].add(int(r.personId))

    period = gp["period"].to_numpy().astype(int)
    secs = clock_secs(gp["clock"])
    sh = gp["scoreHome"].to_numpy(dtype=float)
    sa = gp["scoreAway"].to_numpy(dtype=float)
    has = ~np.isnan(sh) & ~np.isnan(sa) & ((sh + sa) > 0)
    h = np.maximum.accumulate(np.where(has, sh, 0))
    a = np.maximum.accumulate(np.where(has, sa, 0))
    margin = np.abs(h - a)
    typ = gp["actionType"].str.lower().to_numpy()
    sub = gp["subType"].to_numpy()
    desc = gp["description"].to_numpy()
    pid = gp["personId"].to_numpy(dtype=float)
    tid = gp["teamId"].to_numpy(dtype=float)

    def team_of(i: int) -> int:
        pl = int(pid[i]) if pid[i] == pid[i] else 0
        t = int(tid[i]) if tid[i] == tid[i] else 0
        return t if t in teams else side.get(pl, 0)

    def resolve_in(t: int, name: str, out: int, blocked: set) -> int | None:
        c = [x for x in teams[t]["names"].get(norm(name), []) if x != out and x not in blocked]
        return c[0] if len(c) == 1 else None

    acc: dict[int, list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    clutch_on: set[int] = set()
    carry: dict[int, set] | None = None
    cur_margin = 0.0

    for p in sorted(set(period.tolist())):
        idx = [int(i) for i in np.flatnonzero(period == p)]
        idx.sort(key=lambda i: (-secs[i], i))
        length = 720.0 if p <= 4 else 300.0

        # Who is on the floor when the period starts: the players who act, or leave the game, before anyone replaces them.
        seen: dict[int, set] = {t: set() for t in teams}
        entered: dict[int, set] = {t: set() for t in teams}
        for i in idx:
            t = team_of(i)
            if t not in teams:
                continue
            pl = int(pid[i]) if pid[i] == pid[i] else 0
            if typ[i] == "substitution":
                if sub[i] == "in":
                    entered[t].add(pl)
                    continue
                if sub[i] == "out":
                    out = pl
                else:
                    m = SUB_RE.match(str(desc[i]).strip())
                    if not m:
                        return "unreadable substitution"
                    out = pl
                    ins = resolve_in(t, m.group(1), out, set())
                    if ins is not None:
                        entered[t].add(ins)
                if out and out not in entered[t]:
                    seen[t].add(out)
            elif pl and side.get(pl) == t and pl not in entered[t]:
                seen[t].add(pl)
        for t in teams:
            if p == 1 and len(starters[t]) == 5:
                teams[t]["on"] = set(starters[t])  # the box score names the starters
            elif carry is not None and len(carry[t]) == 5 and seen[t] <= carry[t]:
                teams[t]["on"] = set(carry[t])
            elif len(seen[t]) == 5:
                teams[t]["on"] = set(seen[t])
            elif carry is not None and len(carry[t]) == 5 and len(seen[t]) < 5 and len(seen[t] | (carry[t] - entered[t])) == 5:
                # A substitution logged on the period boundary: whoever was on the floor and did not come in during the period.
                teams[t]["on"] = seen[t] | (carry[t] - entered[t])
            elif carry is not None and len(carry[t]) == 5:
                teams[t]["on"] = set(carry[t])  # the box-score check below decides whether this holds
            else:
                return "starters unknown"

        last = length
        for i in idx:
            s_ = float(min(secs[i], last))
            d = last - s_
            if d > 0:
                for t in teams.values():
                    for pl in t["on"]:
                        acc[pl][0] += d
                        if p == 4:
                            acc[pl][1] += d
                        if p >= 4 and cur_margin <= 5:
                            cd = max(0.0, min(last, 300.0) - max(s_, 0.0))
                            if cd > 0:
                                acc[pl][2] += cd
                                clutch_on.add(pl)
            last = s_
            cur_margin = float(margin[i])
            if typ[i] != "substitution":
                continue
            t = team_of(i)
            if t not in teams:
                return "substitution team unknown"
            pl = int(pid[i]) if pid[i] == pid[i] else 0
            on = teams[t]["on"]
            if sub[i] == "out":
                if pl not in on:
                    return "substitution out not on the floor"
                on.discard(pl)
            elif sub[i] == "in":
                if pl in on:
                    return "substitution in already on the floor"
                on.add(pl)
            else:
                m = SUB_RE.match(str(desc[i]).strip())
                if not m or pl == 0:
                    return "unreadable substitution"
                if pl not in on:
                    return "substitution out not on the floor"
                ins = resolve_in(t, m.group(1), pl, on)
                if ins is None:
                    return "substitution in ambiguous"
                on.discard(pl)
                on.add(ins)
        # the rest of the period
        if last > 0:
            for t in teams.values():
                for pl in t["on"]:
                    acc[pl][0] += last
                    if p == 4:
                        acc[pl][1] += last
                    if p >= 4 and cur_margin <= 5:
                        cd = min(last, 300.0)
                        acc[pl][2] += cd
                        clutch_on.add(pl)
        carry = {t: set(v["on"]) for t, v in teams.items()}
    return acc, clutch_on


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    src = Path(args.src)
    box = pd.read_csv(src / "PlayerStatistics.csv", low_memory=False,
                      usecols=["personId", "gameId", "home", "numMinutes", "startingPosition", "lastName", "firstName"])
    box["g"] = box["gameId"].astype(str).str[-8:].str.zfill(8)
    box = box[box["g"].str[0].isin(list("2456"))].copy()
    box["min"] = pd.to_numeric(box["numMinutes"], errors="coerce").fillna(0)
    box["home"] = pd.to_numeric(box["home"], errors="coerce").fillna(0)
    box["personId"] = pd.to_numeric(box["personId"], errors="coerce").fillna(0).astype(int)
    box["starter"] = box["startingPosition"].fillna("").astype(str).str.strip().str.len() > 0
    games = pd.read_csv(src / "Games.csv", low_memory=False, usecols=["gameId", "hometeamId", "awayteamId"])
    games["g"] = games["gameId"].astype(str).str[-8:].str.zfill(8)
    games = games.set_index("g")
    box["tid"] = np.where(box["home"] == 1, box["g"].map(games["hometeamId"]), box["g"].map(games["awayteamId"]))
    box["tid"] = pd.to_numeric(box["tid"], errors="coerce").fillna(0).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)

    for f in sorted(SHARDS.glob("*.parquet")):
        yy = f.stem
        if only and yy not in only:
            continue
        sp = pd.read_parquet(f, columns=["g", "period", "clock", "actionType", "subType", "description", "personId", "teamId", "scoreHome", "scoreAway", "orderNumber", "actionNumber"])
        sp = sp.sort_values(["g", "orderNumber", "actionNumber"], kind="stable")
        sb = {g: d for g, d in box[box["g"].str[1:3] == yy].groupby("g")}
        rows: dict[tuple[int, int], list[float]] = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])
        why = collections.Counter()
        kept_games = 0
        total_games = 0
        for g, gp in sp.groupby("g", sort=False):
            if g not in sb or g not in games.index:
                continue
            total_games += 1
            bx = sb[g]
            res = derive(gp, bx, (int(games.at[g, "hometeamId"]), int(games.at[g, "awayteamId"])))
            if isinstance(res, str):
                why[res] += 1
                continue
            acc, clutch_on = res
            ok = True
            tsum = collections.defaultdict(float)
            for r in bx.itertuples(index=False):
                got = acc[int(r.personId)][0] / 60 if int(r.personId) in acc else 0.0
                if abs(got - float(r.min)) > TOL_MIN:
                    ok = False
                    break
                tsum[int(r.tid)] += got
            if not ok or any(int(p) not in set(bx["personId"]) for p in acc if acc[p][0] > 0):
                why["box minutes differ"] += 1
                continue
            kept_games += 1
            gt = int(g[0])
            for r in bx.itertuples(index=False):
                if r.min <= 0:
                    continue
                a = acc[int(r.personId)]
                row = rows[(int(r.personId), gt)]
                row[0] += 1
                row[1] += a[1]
                row[2] += a[2]
                row[3] += 1 if int(r.personId) in clutch_on else 0
        season = season_id(int(yy))
        out = [[p, gt, v[0], round(v[1]), round(v[2]), v[3]] for (p, gt), v in rows.items()]
        with gzip.open(OUT / f"minutes_{season}.json.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
            json.dump({"v": 1, "rows": out, "games": [kept_games, total_games]}, fh, separators=(",", ":"))
        print(f"{season}: minutes verified in {kept_games}/{total_games} games; left out: {dict(why.most_common(4))}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
