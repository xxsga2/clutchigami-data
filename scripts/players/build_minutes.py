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
    player of a side (within one minute, the box score rounds).
  * When that fails (a namesake came in, someone played a whole period without a recorded play), `solve_team` plays through
    every lineup history the rows allow and keeps those that reproduce the box minutes. The side counts only when all of
    them agree on the 4th-quarter and clutch seconds, or one alone also reproduces every player's box-score +/-.
    Truth test: 8,391 sides with a known answer solved again with starters / incoming ids hidden, 0 wrong.
  * Otherwise the side is left out ("left") and the site shows "–" with the reason, never a guessed number.
Row layout: [personId, gameType digit (2 regular season / 4 playoffs), verified games, Q4 seconds, clutch seconds,
games with clutch time on the floor].
"""
from __future__ import annotations

import argparse
import collections
import gzip
import itertools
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


def board(per: np.ndarray, sec: np.ndarray, sh: np.ndarray, sa: np.ndarray) -> tuple[np.ndarray, ...]:
    """Score before and after every row (home before, away before, home after, away after), read in clock order: older feeds
    list some rows out of order, so the row above is not always the play before. Rows of one clock that carry a score go by
    the points on the board, the others keep their place."""
    h, a = np.nan_to_num(sh), np.nan_to_num(sa)
    n = len(h)
    pts = h + a
    order = np.lexsort((np.arange(n), -sec, per))
    i = 0
    while i < n:
        j = i
        while j < n and per[order[j]] == per[order[i]] and sec[order[j]] == sec[order[i]]:
            j += 1
        slot = [k for k in range(i, j) if pts[order[k]] > 0]
        for k, row in zip(slot, sorted((order[k] for k in slot), key=lambda r: (pts[r], r))):
            order[k] = row
        i = j
    ch, ca = np.maximum.accumulate(h[order]), np.maximum.accumulate(a[order])
    out = tuple(np.zeros(n) for _ in range(4))
    for arr, v in zip(out, (np.r_[0.0, ch[:-1]], np.r_[0.0, ca[:-1]], ch, ca)):
        arr[order] = v
    return out


def repair_feed(sp: pd.DataFrame) -> pd.DataFrame:
    """Two faults of the source, put right before anything is read. Three 2000-01 games pad the kind of play with spaces. Two
    playoff games (49600063, 49700045) write the points still to come, so the board runs from the final score down to the last
    basket; the score after a basket is then the final minus what the next basket shows. Clocks and quarters are right there."""
    sp = sp.copy()
    for c in ("actionType", "subType"):
        sp[c] = sp[c].fillna("").str.strip()
    h, a = sp["scoreHome"].fillna(0).to_numpy(dtype=float), sp["scoreAway"].fillna(0).to_numpy(dtype=float)
    d = pd.DataFrame({"g": sp["g"].to_numpy(), "per": sp["period"].to_numpy(dtype=float), "sec": clock_secs(sp["clock"]), "t": h + a})
    d = d[d["t"] > 0].sort_values(["g", "per", "sec"], ascending=[True, True, False], kind="stable")
    ends = d.groupby("g")["t"].agg(["first", "last", "max"])
    for g in ends.index[(ends["first"] == ends["max"]) & (ends["first"] > 100) & (ends["last"] < 10)]:
        at = d.index[d["g"] == g].to_numpy()
        at = at[np.argsort(-d.loc[at, "t"].to_numpy(), kind="stable")]
        if len(set(d.loc[at, "t"])) < 50:
            continue
        # Rows of one total (a basket and its replay) share the score after it.
        total = d.loc[at, "t"].to_numpy()
        nh, na = h[at].copy(), a[at].copy()
        for i in range(len(at)):
            later = np.flatnonzero(total < total[i])
            j = at[later[0]] if len(later) else None
            nh[i], na[i] = h[at[0]] - (h[j] if j is not None else 0), a[at[0]] - (a[j] if j is not None else 0)
        sp.iloc[at, sp.columns.get_loc("scoreHome")] = nh
        sp.iloc[at, sp.columns.get_loc("scoreAway")] = na
        print(f"  {g}: the source counts the score backwards; turned round", flush=True)
    return sp


def wrong_side(box: pd.DataFrame, sp: pd.DataFrame, games: pd.DataFrame) -> dict[tuple[str, int], int]:
    """{(game, player): team id} for box-score rows under the wrong team: every play of the player (five or more) belongs to
    the other team of that game. One row in the archive (Marciulionis, 29600070)."""
    p = sp[(sp["teamId"] > 0) & (sp["personId"] > 0) & (sp["personId"] < 1_600_000_000)]
    t = p.groupby(["g", "personId"])["teamId"].agg(["min", "max", "size"]).reset_index()
    t = t[(t["min"] == t["max"]) & (t["size"] >= 5)]
    m = box[["g", "personId", "tid"]].merge(t, on=["g", "personId"])
    out = {}
    for r in m[(m["tid"] > 0) & (m["tid"] != m["min"])].itertuples(index=False):
        if r.g in games.index and int(r.min) in (int(games.at[r.g, "hometeamId"]), int(games.at[r.g, "awayteamId"])):
            out[(r.g, int(r.personId))] = int(r.min)
            print(f"  {r.g}: player {int(r.personId)} is listed under the wrong team; moved to {int(r.min)}", flush=True)
    return out


def read_second(folder: Path | None, yy: str) -> pd.DataFrame | None:
    """The second play-by-play source (Kaggle szymonjwiak/nba-play-by-play-data-1997-2023, pbp<season end year>.csv) in the
    column layout of the main feed's shards. Same games, ids and wording as the main feed's older seasons."""
    if folder is None:
        return None
    f = Path(folder) / f"pbp{(1900 + int(yy) if int(yy) >= 96 else 2000 + int(yy)) + 1}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=["gameid", "period", "clock", "h_pts", "a_pts", "team", "playerid", "type", "subtype", "result", "desc"],
                    low_memory=False, dtype={c: str for c in ("clock", "team", "type", "subtype", "result", "desc")})
    desc = d["desc"].fillna("").str.strip()
    kind = d["type"].fillna("").str.strip()
    kind = kind.mask((kind == "") & desc.str.contains(r"\bSTEAL \(\d+ STL\)"), "steal").mask((kind == "") & desc.str.contains(r"\bBLOCK \(\d+ BLK\)"), "block")
    return repair_feed(pd.DataFrame({
        "g": d["gameid"].astype(str).str[-8:].str.zfill(8), "period": pd.to_numeric(d["period"], errors="coerce"), "clock": d["clock"].fillna(""),
        "actionType": kind, "subType": d["subtype"].fillna("").str.strip(), "description": desc,
        "personId": pd.to_numeric(d["playerid"], errors="coerce"), "teamId": np.nan, "teamTricode": d["team"].fillna(""),
        "assistPersonId": np.nan, "stealPersonId": np.nan, "blockPersonId": np.nan, "shotResult": d["result"].fillna(""),
        "scoreHome": pd.to_numeric(d["h_pts"], errors="coerce"), "scoreAway": pd.to_numeric(d["a_pts"], errors="coerce"),
        "orderNumber": np.nan, "actionNumber": np.arange(len(d), dtype=float)}).dropna(subset=["period"]).reset_index(drop=True))


def with_second(sp: pd.DataFrame, second: pd.DataFrame | None) -> pd.DataFrame:
    """The main feed, with the games it does not have (20600975, 20700753, 51900111) or cuts off before the 4th quarter (eight
    of 10-11 March 2020) read from the second source instead."""
    if second is None:
        return sp
    n = sp.groupby("g")["period"].nunique()
    short = set(n[n < 4].index) & set(second.loc[second["period"] == 4, "g"])
    short |= {g for g in set(second["g"]) - set(sp["g"]) if g[0] in "2456"}
    if short:
        print(f"  missing or cut off in the main feed, read from the second source: {sorted(short)}", flush=True)
        sp = pd.concat([sp[~sp["g"].isin(short)], second.loc[second["g"].isin(short), list(sp.columns)]], ignore_index=True)
    return sp


def played_periods(period: np.ndarray, pid: np.ndarray) -> list[int]:
    """Periods in order, without an overtime the feed opens but never plays (22600111: one row, no player, after 131-122)."""
    return [p for p in sorted(set(period.tolist())) if p <= 4 or (pid[period == p] > 0).any()]


def clock_secs(col: pd.Series) -> np.ndarray:
    m = col.astype(str).str.extract(r"^(?:PT)?(\d+)[M:](\d+(?:\.\d+)?)S?$")
    return (pd.to_numeric(m[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(m[1], errors="coerce").fillna(0)).to_numpy()


SUB_RE = re.compile(r"^SUB:\s*(.+?)\s+FOR\s+(.+)$")
REPLACED_RE = re.compile(r"\breplaced by\s+(.+)$")  # part of 2019-20: "[OKC] substitution Noel replaced by Muscala", tagged "out"


def incoming(sub: str, desc) -> str | None:
    """Name of the player coming in when one row holds the whole substitution, else None (separate "in" / "out" rows)."""
    text = str(desc).strip()
    m = REPLACED_RE.search(text) if sub == "out" else None if sub == "in" else SUB_RE.match(text)
    return m.group(1) if m else None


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
    _, _, h, a = board(period, secs, sh, sa)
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

    for p in played_periods(period, pid):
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
                name = incoming(sub[i], desc[i])
                out = pl
                if name is None and sub[i] != "out":
                    return "unreadable substitution"
                if name is not None:
                    ins = resolve_in(t, name, out, set())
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
            name = incoming(sub[i], desc[i])
            if sub[i] == "out" and name is None:
                if pl not in on:
                    return "substitution out not on the floor"
                on.discard(pl)
            elif sub[i] == "in":
                if pl in on:
                    return "substitution in already on the floor"
                on.add(pl)
            else:
                if name is None or pl == 0:
                    return "unreadable substitution"
                if pl not in on:
                    return "substitution out not on the floor"
                ins = resolve_in(t, name, pl, on)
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


MAX_PERIOD = 4000  # lineups tried per team and period before the game is given up
MAX_GAME = 20000
BENCH_TYPES = {"technical", "ejection", "violation", "timeout", "review", "challenge", "period", "game", "stoppage"}


def solve_team(gp: pd.DataFrame, bx: pd.DataFrame, t: int, team_ids: tuple[int, int]):
    """Every way one team's floor can have changed that reproduces the box score; used only if they all say the same.

    The unknowns are who started a period without leaving a play, and which of two namesakes a substitution means. Each
    combination is played through and kept only when every player of the team lands within one minute of his box-score
    minutes. The result counts when all remaining combinations give every player the same 4th-quarter and clutch seconds,
    or when exactly one such answer also reproduces every player's box-score +/-. Returns {pid: [total, q4, clutch, pm]}
    or a reason string."""
    mine = bx[bx["tid"] == t]
    box_s = {int(r.personId): float(r.min) * 60 for r in mine.itertuples(index=False)}
    box_pm = {int(r.personId): float(r.pm) for r in mine.itertuples(index=False)}
    roster = set(box_s)
    names: dict[str, set] = collections.defaultdict(set)
    for r in mine.itertuples(index=False):
        names[norm(r.lastName)].add(int(r.personId))
        names[norm(str(r.firstName)[:1] + str(r.lastName))].add(int(r.personId))
    starters = {int(r.personId) for r in mine.itertuples(index=False) if r.starter}
    has_min = sum(box_s.values()) > 0
    sign = 1 if t == team_ids[0] else -1

    period = gp["period"].to_numpy().astype(int)
    secs = clock_secs(gp["clock"])
    sh = gp["scoreHome"].to_numpy(dtype=float)
    sa = gp["scoreAway"].to_numpy(dtype=float)
    _, _, h, a = board(period, secs, sh, sa)
    typ = gp["actionType"].fillna("").str.lower().to_numpy()
    sub = gp["subType"].fillna("").to_numpy()
    desc = gp["description"].to_numpy()
    pid = gp["personId"].to_numpy(dtype=float)
    pers = played_periods(period, pid)
    before = 0.0
    solutions: list[list[dict]] = []
    for p in pers:
        idx = [int(i) for i in np.flatnonzero(period == p)]
        idx.sort(key=lambda i: (-secs[i], i))
        length = 720.0 if p <= 4 else 300.0
        # Everything a stint adds depends only on the clock it starts and ends at. Points at the clock of a substitution belong
        # to the players on the floor before it (free throws count for the lineup of the foul), except a basket logged after
        # it, or free throws whose foul is logged after it (a technical foul in the middle of a trip: only its own free throw).
        clocks = sorted({min(float(secs[i]), length) for i in idx} | {length, 0.0}, reverse=True)
        end_margin: dict[float, float] = {}
        late: dict[float, float] = collections.defaultdict(float)  # points scored by the lineup that came in at that clock
        m = before
        ev: dict[float, list[int]] = collections.defaultdict(list)
        for i in idx:
            ev[min(float(secs[i]), length)].append(i)
        for c in clocks:
            subbed = fouled = tech = False
            for i in ev[c]:
                step = float(h[i] - a[i]) - m
                m += step
                if typ[i] == "substitution":
                    subbed, fouled, tech = True, False, False
                elif typ[i] == "foul":
                    is_tech = "tech" in f"{sub[i]} {desc[i]}".lower() or "t.foul" in str(desc[i]).lower()
                    tech, fouled = tech or is_tech, fouled or not is_tech
                shot_ft = typ[i].replace(" ", "") == "freethrow"
                if step and subbed and (fouled or tech or not shot_ft):
                    late[c] += step
                if shot_ft:
                    tech = False
            end_margin[c] = m
        cl_at = {clocks[0]: 0.0}
        for c0, c1 in zip(clocks, clocks[1:]):
            on5 = p >= 4 and abs(end_margin[c0]) <= 5
            cl_at[c1] = cl_at[c0] + (max(0.0, min(c0, 300.0) - c1) if on5 else 0.0)
        # A period opens before anything at its first clock is scored.
        def at(c: float, start: bool = False):
            return (length - c, length - c if p == 4 else 0.0, cl_at[c], sign * ((before if start else end_margin[c] - late[c]) - before))

        steps = []
        bad = None
        for c in clocks:
            acts, outs, ins = [], [], []
            for i in ev[c]:
                pl = int(pid[i]) if pid[i] == pid[i] else 0
                if typ[i] == "substitution":
                    name = incoming(sub[i], desc[i])
                    if sub[i] == "in":
                        if pl in roster:
                            ins.append(frozenset([pl]))
                    elif sub[i] == "out" and name is None:
                        if pl in roster:
                            outs.append(pl)
                    elif pl in roster:
                        if name is None:
                            bad = "unreadable substitution"
                            break
                        cand = names.get(norm(name), set()) - {pl}
                        outs.append(pl)
                        ins.append(frozenset(cand) if cand else frozenset(roster - {pl}))
                elif pl in roster and typ[i] not in BENCH_TYPES and not (typ[i] == "foul" and "tech" in f"{sub[i]} {desc[i]}".lower().replace("t.foul", "tech")):
                    acts.append(pl)
            if bad:
                break
            if len(outs) != len(ins):
                bad = "substitution without a pair"
                break
            if acts or outs:
                steps.append((c, acts, outs, ins))
        if bad:
            return bad

        found: dict[tuple, dict] = {}
        nodes = 0
        known = starters if p == pers[0] and len(starters) == 5 else None

        def finish(on, since, acc):
            out = {q: list(v) for q, v in acc.items()}
            e = at(0.0)[:3] + (sign * (end_margin[0.0] - before),)
            for q in on:
                s0 = since[q]
                v = out.setdefault(q, [0.0] * 4)
                for k in range(4):
                    v[k] += e[k] - s0[k]
            key = tuple(sorted((q, tuple(round(x, 1) for x in v)) for q, v in out.items()))
            found[key] = out

        start0 = at(length, True)
        # state: step, on the floor, since when, accumulated, players already placed, unknown starters left
        stack = [(0, frozenset(known or ()), {q: start0 for q in (known or ())}, {}, frozenset(known or ()), 0 if known else 5)]
        while stack:
            nodes += 1
            if nodes > MAX_PERIOD or len(found) > MAX_PERIOD:
                return "too many possible lineups"
            k, on, since, acc, seen, unk = stack.pop()
            if k == len(steps):
                if unk == 0:
                    finish(on, since, acc)
                else:
                    for combo in itertools.combinations(sorted(roster - seen), unk):
                        finish(on | set(combo), {**since, **{q: start0 for q in combo}}, acc)
                continue
            c, acts, outs, ins = steps[k]
            moving = set(outs).union(*ins) if ins else set(outs)
            on2, since2, seen2 = set(on), dict(since), set(seen)
            dead = False
            for q in acts:
                if q not in seen2 and q not in moving:
                    if unk == 0:
                        dead = True  # he acts, but five others hold the floor
                        break
                    unk -= 1
                    on2.add(q)
                    since2[q] = start0
                    seen2.add(q)
            if dead:
                continue
            if not outs:
                stack.append((k + 1, frozenset(on2), since2, acc, frozenset(seen2), unk))
                continue
            here = at(c)
            for pick in set(itertools.product(*ins)):
                delta = collections.Counter(pick)
                delta.subtract(outs)
                on3, since3, seen3, unk3 = set(on2), dict(since2), set(seen2), unk
                acc3 = {q: v for q, v in acc.items()}
                ok = True
                for q, d in delta.items():
                    if d == 0:
                        continue
                    if d == -1:
                        if q not in on3:
                            if q in seen3 or unk3 == 0:
                                ok = False
                                break
                            unk3 -= 1
                            since3[q] = start0
                        else:
                            on3.discard(q)
                        s0 = since3.pop(q)
                        old = acc3.get(q, (0.0,) * 4)
                        acc3[q] = tuple(old[j] + here[j] - s0[j] for j in range(4))
                        seen3.add(q)
                    elif d == 1:
                        if q in on3:
                            ok = False
                            break
                        on3.add(q)
                        since3[q] = here
                        seen3.add(q)
                    else:
                        ok = False
                        break
                if ok and len(on3) + unk3 == 5:
                    stack.append((k + 1, frozenset(on3), since3, acc3, frozenset(seen3), unk3))
        if not found:
            return "no lineup fits the substitutions"
        solutions.append(list(found.values()))
        before = end_margin[0.0]

    # Join the periods; a player over his box minutes, or no longer able to reach them, ends the branch.
    tol = TOL_MIN * 60 + 0.5
    lengths = [720.0 if p <= 4 else 300.0 for p in pers]
    partial: list[dict] = [{}]
    for n, sols in enumerate(solutions):
        rest = sum(lengths[n + 1:])
        nxt: dict[tuple, dict] = {}
        for base in partial:
            for s in sols:
                got = {q: list(v) for q, v in base.items()}
                for q, v in s.items():
                    w = got.setdefault(q, [0.0] * 4)
                    for j in range(4):
                        w[j] += v[j]
                if has_min and any(got.get(q, (0.0,))[0] > b + tol or got.get(q, (0.0,))[0] + rest < b - tol for q, b in box_s.items()):
                    continue
                nxt[tuple(sorted((q, tuple(round(x, 1) for x in v)) for q, v in got.items()))] = got
                if len(nxt) > MAX_GAME:
                    return "too many possible lineups"
        partial = list(nxt.values())
        if not partial:
            return "box minutes differ"

    def same(xs: list[dict]) -> bool:
        ps = set().union(*xs)
        z = (0.0,) * 4
        return all(max(x.get(q, z)[j] for x in xs) - min(x.get(q, z)[j] for x in xs) <= 1 for q in ps for j in (1, 2))

    exact = [x for x in partial if all(abs(x.get(q, (0.0,) * 4)[3] - v) < 0.5 for q, v in box_pm.items() if v == v)]
    how = "pm" if exact else "min"
    if has_min and same(partial):
        return partial[0], how
    if exact and same(exact) and (has_min or len(exact) == 1):
        return exact[0], how
    return "several lineups fit the box score"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--only", default="")
    ap.add_argument("--extra", default="", help="folder with the second source's pbp<year>.csv")
    args = ap.parse_args()
    if args.extra and not any(Path(args.extra).glob("pbp*.csv")):
        sys.exit(f"--extra {args.extra}: no pbp<year>.csv there; nothing written")
    if not args.extra and args.only != "26":
        print("WARNING: no --extra: completed seasons lose the minutes that only the second source gives", flush=True)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    src = Path(args.src)
    box = pd.read_csv(src / "PlayerStatistics.csv", low_memory=False,
                      usecols=["personId", "gameId", "home", "numMinutes", "plusMinusPoints", "startingPosition", "lastName", "firstName"])
    box["g"] = box["gameId"].astype(str).str[-8:].str.zfill(8)
    box = box[box["g"].str[0].isin(list("2456"))].copy()
    box["min"] = pd.to_numeric(box["numMinutes"], errors="coerce").fillna(0)
    box["pm"] = pd.to_numeric(box["plusMinusPoints"], errors="coerce")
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
        sp = repair_feed(sp)
        for (g, p), t in wrong_side(box[box["g"].str[1:3] == yy], sp, games).items():
            box.loc[(box["g"] == g) & (box["personId"] == p), "tid"] = t
        second = read_second(Path(args.extra) if args.extra else None, yy)
        sp = with_second(sp, second).sort_values(["g", "orderNumber", "actionNumber"], kind="stable")
        other = {} if second is None else {g: d for g, d in second.groupby("g")}
        sb = {g: d for g, d in box[box["g"].str[1:3] == yy].groupby("g")}
        rows: dict[tuple[int, int], list[float]] = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])
        why = collections.Counter()
        solved = collections.Counter()
        left: list[str] = []
        sides = 0
        kept_games = 0
        total_games = 0
        for g, gp in sp.groupby("g", sort=False):
            if g not in sb or g not in games.index:
                continue
            total_games += 1
            bx = sb[g]
            teams = (int(games.at[g, "hometeamId"]), int(games.at[g, "awayteamId"]))
            res = derive(gp, bx, teams)
            known: dict[int, dict] = {}  # side -> {pid: (total, q4, clutch) seconds}
            if not isinstance(res, str):
                acc = res[0]
                off = {int(r.tid) for r in bx.itertuples(index=False) if abs(acc[int(r.personId)][0] / 60 - float(r.min)) > TOL_MIN}
                known = {t: {int(p): acc[int(p)] for p in bx.loc[bx["tid"] == t, "personId"]} for t in teams if t not in off}
            for t in teams:
                if t in known:
                    continue
                got = solve_team(gp, bx, t, teams)
                if isinstance(got, str) and g in other:
                    alt = solve_team(other[g], bx, t, teams)
                    got = got if isinstance(alt, str) else (alt[0], "second source, " + alt[1])
                if isinstance(got, str):
                    why[got] += 1
                    left.append(f"{g}:{t}")
                else:
                    known[t] = got[0]
                    solved[got[1]] += 1
            kept_games += len(known) == 2
            sides += len(known)
            gt = int(g[0])
            for r in bx.itertuples(index=False):
                if int(r.tid) not in known:
                    continue
                a = known[int(r.tid)].get(int(r.personId), (0.0, 0.0, 0.0))
                # A stint under a minute is written as 0 minutes by the source: the derivation says who was on the floor
                # (it reproduced the side's box minutes in this game, so a 0 here is a real DNP).
                if r.min <= 0 and a[0] <= 0:
                    continue
                row = rows[(int(r.personId), gt)]
                row[0] += 1
                row[1] += a[1]
                row[2] += a[2]
                row[3] += 1 if a[2] > 0 else 0
        season = season_id(int(yy))
        out = [[p, gt, v[0], round(v[1]), round(v[2]), v[3]] for (p, gt), v in rows.items()]
        with gzip.open(OUT / f"minutes_{season}.json.gz", "wt", encoding="utf-8", compresslevel=9) as fh:
            json.dump({"v": 1, "rows": out, "games": [kept_games, total_games], "sides": [sides, 2 * total_games], "left": left}, fh, separators=(",", ":"))
        print(f"{season}: minutes verified for {sides}/{2 * total_games} team-games ({kept_games}/{total_games} whole games); by the lineup search {dict(solved)}; left out: {dict(why)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
