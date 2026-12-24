"""Real running scores of the 4th quarter, straight from the play-by-play, for the win-probability chart hover.

    python scripts/build_scores.py [--only 26,25]

Reads the per-season shards that build_players.py leaves in scripts/.cache/pbp_shards (so run that first, or
its --reuse-shards path, once) and writes scripts/out/players/scores_<season>.json.gz:

    {"v": 1, "games": {"<8-digit game id>": [h0, a0, sec, h, a, sec, h, a, ...]},
     "lines": {"<8-digit game id>": [h1, a1, h2, a2, h3, a3, h4, a4, (h5, a5, ...)]}}

`lines` is the score at the end of every period (home, away, cumulative), overtimes included, for games whose last
pair equals the final score of Games.csv (pass it with --games), so the site can show a real line score with OT columns.

h0 / a0 = home / away score when the 4th quarter starts (the last score of the 3rd quarter); each following
triple is a change of the score inside Q4 with the clock (seconds left, whole seconds) at which it happened.
The score at a clock second s is the last triple whose sec >= s. Nothing is estimated: a game whose feed does
not give a plain, never-decreasing score in Q4 (jumps over 4 points between two rows, a decrease, or no score
before the quarter) is counted from its made baskets instead, and used only when both teams' baskets add up to the known
final score (count_game). Otherwise it is left out, and the site shows the verified margin and says why the score is missing.
A line that does not reach the known final (the feed lost a point or its last minutes: 22400072, 22500029, 41900305) is read
from the second source (--cross) when that one does reach it.

--keep <folder with the published scores_*.json.gz> corrects those files instead of writing them anew: every entry stays as it
is unless the baskets prove a missing or wrong one, or the same scores have a clock that came too late.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from build_minutes import read_second, with_second

ROOT = Path(__file__).resolve().parent
SHARDS = ROOT / ".cache" / "pbp_shards"
OUT = ROOT / "out" / "players"


def season_id(yy: int) -> str:
    start = 1900 + yy if yy >= 96 else 2000 + yy
    return f"{start}_{(start + 1) % 100:02d}"


def clock_seconds(col: pd.Series) -> pd.Series:
    m = col.astype(str).str.extract(r"^(?:PT)?(\d+)[M:](\d+(?:\.\d+)?)S?$")
    return pd.to_numeric(m[0], errors="coerce").fillna(0) * 60 + pd.to_numeric(m[1], errors="coerce").fillna(0)


def build_game(gp: pd.DataFrame) -> list[int] | None:
    """Score changes of Q4. Older feeds list rows out of order, but a score only ever goes up, so the rows that
    carry a score are put in order by the points on the board (home + away) and the clock must then run down."""
    # A 0-0 row after the tip is the feed's "no score on this row" (older seasons write 0 / blank on every
    # non-scoring row); a real game is never 0-0 again once it is under way, so those rows carry no score.
    has = gp["scoreHome"].notna() & gp["scoreAway"].notna() & ((gp["scoreHome"] + gp["scoreAway"]) > 0)
    scored = gp[has].copy()
    scored["secs"] = np.rint(clock_seconds(scored["clock"]).to_numpy()).astype(int)
    scored["tot"] = scored["scoreHome"] + scored["scoreAway"]
    pre = scored[scored["period"] < 4]
    q4 = scored[scored["period"] == 4]
    if pre.empty or q4.empty:
        return None
    # A score stands from the first row that shows it; a later row (a replay review, a rebound typed in afterwards) can repeat it.
    text = q4["description"].fillna("").str.strip()
    shots = q4[text.str.contains(r"\(\d+ PTS\)") & ~text.str.startswith("MISS")].groupby(["scoreHome", "scoreAway"])["secs"].max().to_dict()
    q4 = q4.assign(secs=q4.groupby(["scoreHome", "scoreAway"])["secs"].transform("max"))
    base = pre.sort_values(["tot", "scoreHome"], kind="stable").iloc[-1]
    ch, ca, csec = float(base["scoreHome"]), float(base["scoreAway"]), 720
    out = [int(ch), int(ca)]
    for r in q4.sort_values(["tot", "scoreHome"], kind="stable").itertuples(index=False):
        h, a, s = float(r.scoreHome), float(r.scoreAway), int(min(720, max(0, r.secs)))
        if h == ch and a == ca:
            continue
        if h < ch or a < ca or h - ch > 4 or a - ca > 4 or s > csec:
            return None
        ch, ca, csec = h, a, s
        out += [s, int(h), int(a)]
    return basket_clocks(out, shots)


def basket_clocks(line: list[int], shots: dict) -> list[int]:
    """A made basket's own row says when its points were scored; another row can carry the new score under a wrong clock. The
    basket's clock is taken when it lies between the scores around it, otherwise the feed contradicts itself and nothing changes."""
    for _ in range(3):  # two wrong clocks next to each other: the second fits once the first is right
        moved = False
        for k in range(2, len(line), 3):
            own = shots.get((line[k + 1], line[k + 2]))
            before, after = line[k - 3] if k > 2 else 720, line[k + 3] if k + 3 < len(line) else 0
            if own is not None and own != line[k] and after <= own <= before:
                line[k], moved = int(own), True
        if not moved:
            break
    return line


def scores_of(row: list[int]) -> list[int]:
    """A Q4 line without its clocks."""
    return [v for i, v in enumerate(row) if i < 2 or (i - 2) % 3]


def ends_right(row: list[int] | None, last: int, finals: list[tuple[float, float]]) -> bool:
    """Does a Q4 line reach the known final (level before an overtime)? A feed that lost a point or its last minutes does not."""
    return row is not None and (row[-2] == row[-1] if last > 4 else (float(row[-2]), float(row[-1])) in finals)


def made_points(gp: pd.DataFrame) -> pd.DataFrame:
    """Every made basket of a game with its points, side ("h" / "a" by team id), period and clock: the score without the feed's own running score."""
    kind = gp["actionType"].fillna("").str.strip().str.lower()
    text, result = gp["description"].fillna(""), gp["shotResult"].fillna("").str.strip()
    ft = kind.isin(["free throw", "freethrow"])
    fg = kind.isin(["made shot", "2pt", "3pt", "heave"])
    made = (fg & (result == "Made")) | (ft & ((result == "Made") | ((result == "") & ~text.str.contains("MISS") & text.str.contains(r"PTS\)"))))
    d = gp[made].copy()
    d["v"] = np.where(ft[made], 1, np.where((kind[made] == "3pt") | text[made].str.contains("3PT"), 3, 2))
    d["secs"] = np.rint(clock_seconds(d["clock"]).to_numpy()).clip(0, 720).astype(int)
    return d


def count_game(gp: pd.DataFrame, teams: tuple[int, int] | None, finals: list[tuple[float, float]]) -> tuple[list[int], list[int]] | None:
    """Q4 score line and end-of-period scores counted from the made baskets, for a feed whose running score is broken (two 1997 and
    1998 playoff games count it backwards). `teams` = (home id, away id). Only when both teams' baskets add up to a known final
    and the 4th quarter ends at that final or level before an overtime; anything else is None, never a guess."""
    if teams is None:
        return None
    d = made_points(gp)
    if d.empty or not d["teamId"].isin(teams).all():
        return None
    home = d["teamId"] == teams[0]
    last = int(gp["period"].max())
    ends, h, a = [], 0, 0
    for p in range(1, last + 1):
        h += int(d.loc[home & (d["period"] == p), "v"].sum())
        a += int(d.loc[~home & (d["period"] == p), "v"].sum())
        ends += [h, a]
    if last < 4 or (float(h), float(a)) not in finals:
        return None
    if (last == 4) == (ends[6] == ends[7]):
        return None
    h, a = ends[4], ends[5]
    q4 = [h, a]
    for sec, v, at_home in sorted(((int(s), int(v), bool(t)) for s, v, t, p in zip(d["secs"], d["v"], home, d["period"]) if p == 4), key=lambda x: -x[0]):
        h, a = (h + v, a) if at_home else (h, a + v)
        q4 += [sec, h, a]
    return q4, ends


def build_lines(gp: pd.DataFrame, final: tuple[float, float] | None) -> list[int] | None:
    """End-of-period cumulative scores. Rows are ordered by the points on the board inside each period (older feeds
    list rows out of order); the last pair must be the game's final score, and no score may go down."""
    has = gp["scoreHome"].notna() & gp["scoreAway"].notna() & ((gp["scoreHome"] + gp["scoreAway"]) > 0)
    sc = gp[has].copy()
    if sc.empty or final is None:
        return None
    sc["tot"] = sc["scoreHome"] + sc["scoreAway"]
    last_period = int(gp["period"].max())
    out: list[int] = []
    ph, pa = 0.0, 0.0
    for p in range(1, last_period + 1):
        rows = sc[sc["period"] == p]
        if rows.empty:
            return None  # a period with no score at all cannot be told from a missing feed
        r = rows.sort_values(["tot", "scoreHome"], kind="stable").iloc[-1]
        h, a = float(r["scoreHome"]), float(r["scoreAway"])
        if h < ph or a < pa:
            return None
        ph, pa = h, a
        out += [int(h), int(a)]
    if (ph, pa) != final:
        return None
    return out


def box_scores(season: str) -> dict[str, tuple[float, float]]:
    """Final score by adding up the players' points of the box file build_players.py wrote ({} without it)."""
    f = OUT / f"box_{season}.json.gz"
    if not f.exists():
        return {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        games = json.load(fh)["games"]
    return {g: tuple(float(sum(r[4] for r in rows if r[1] == s)) for s in (1, 0)) for g, rows in games.items()}


def second_periods(folder: Path, yy: str) -> dict[str, dict[int, tuple[int, int]]]:
    """Score at the end of every period according to the second source (pbp<season end year>.csv): never-decreasing max per period."""
    year = (1900 + int(yy) if int(yy) >= 96 else 2000 + int(yy)) + 1
    f = folder / f"pbp{year}.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f, usecols=["gameid", "period", "h_pts", "a_pts"], low_memory=False)
    d["k"] = d["gameid"].astype(str).str.zfill(8)
    d["h"] = pd.to_numeric(d["h_pts"], errors="coerce")
    d["a"] = pd.to_numeric(d["a_pts"], errors="coerce")
    per = d.groupby(["k", "period"]).agg(h=("h", "max"), a=("a", "max")).reset_index().sort_values(["k", "period"])
    per["h"] = per.groupby("k")["h"].cummax()
    per["a"] = per.groupby("k")["a"].cummax()
    out: dict[str, dict[int, tuple[int, int]]] = {}
    for k, p, h, a in zip(per["k"], per["period"], per["h"], per["a"]):
        if h == h and a == a:
            out.setdefault(k, {})[int(p)] = (int(h), int(a))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="season codes such as 26,25")
    ap.add_argument("--games", required=True, help="Games.csv of the Kaggle dataset (final scores) for the line scores")
    ap.add_argument("--cross", default="", help="folder with the second source's pbp<year>.csv: a game whose period scores differ between the two sources is left out (never guessed)")
    ap.add_argument("--keep", default="", help="folder with published score files: start from them and change only proven entries")
    args = ap.parse_args()
    if args.cross and not any(Path(args.cross).glob("pbp*.csv")):
        sys.exit(f"--cross {args.cross}: no pbp<year>.csv there; nothing written")
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    finals: dict[str, tuple[float, float]] = {}
    teams: dict[str, tuple[int, int]] = {}
    if args.games:
        gm = pd.read_csv(args.games, low_memory=False, usecols=["gameId", "homeScore", "awayScore", "hometeamId", "awayteamId"])
        gm["k"] = gm["gameId"].astype(str).str[-8:].str.zfill(8)
        finals = {k: (float(h), float(a)) for k, h, a in zip(gm["k"], gm["homeScore"], gm["awayScore"]) if h == h and a == a}
        teams = {k: (int(h), int(a)) for k, h, a in zip(gm["k"], gm["hometeamId"], gm["awayteamId"]) if h == h and a == a}
    OUT.mkdir(parents=True, exist_ok=True)
    for f in sorted(SHARDS.glob("*.parquet")):
        yy = f.stem
        if only and yy not in only:
            continue
        sp = pd.read_parquet(f, columns=["g", "period", "clock", "orderNumber", "actionNumber", "scoreHome", "scoreAway", "personId",
                                         "teamId", "actionType", "description", "shotResult"])
        second = read_second(Path(args.cross) if args.cross else None, yy)
        sp = with_second(sp, second).sort_values(["g", "period", "orderNumber", "actionNumber"], kind="stable")
        other = {} if second is None else {g: d for g, d in second.groupby("g")}
        games: dict[str, list[int]] = {}
        lines: dict[str, list[int]] = {}
        kept = None
        if args.keep:
            with gzip.open(Path(args.keep) / f"scores_{season_id(int(yy))}.json.gz", "rt", encoding="utf-8") as fh:
                kept = json.load(fh)
        changes = {"added": [], "ends": [], "clock": [], "periods": []}
        total = 0
        box_final = box_scores(season_id(int(yy)))
        for g, gp in sp.groupby("g", sort=False):
            total += 1
            last = gp["period"].max()
            if last > 4 and not (gp.loc[gp["period"] == last, "personId"] > 0).any():
                gp = gp[gp["period"] < last]  # an overtime the feed opens but never plays (22600111)
            alt = other.get(g)
            row = build_game(gp)
            if row is None and alt is not None:
                row = build_game(alt)
            known = [f for f in (finals.get(str(g)), box_final.get(str(g))) if f is not None]
            if known and alt is not None and not ends_right(row, int(last), known):
                whole = build_game(alt)
                if ends_right(whole, int(last), known):
                    row = whole
            counted = count_game(gp, teams.get(str(g)), known)
            if kept is not None:
                old, old_ln = kept["games"].get(str(g)), kept["lines"].get(str(g))
                if old is None and counted is not None:
                    old = counted[0]
                    changes["added"].append(str(g))
                elif row is not None and known and not ends_right(old, int(last), known) and ends_right(row, int(last), known):
                    old = row
                    changes["ends"].append(str(g))
                elif old is not None and row is not None and row != old and scores_of(row) == scores_of(old):
                    old = row
                    changes["clock"].append(str(g))
                if counted is not None and old_ln != counted[1]:
                    old_ln = counted[1]
                    changes["periods"].append(str(g))
                if old is not None:
                    games[str(g)] = old
                if old_ln is not None:
                    lines[str(g)] = old_ln
                continue
            if row is None and counted is not None:
                row = counted[0]
            if row is not None:
                games[str(g)] = row
            ln = build_lines(gp, finals.get(str(g)))
            if ln is None and alt is not None:
                ln = build_lines(alt, finals.get(str(g)))
            if ln is None and box_final.get(str(g)) not in (None, finals.get(str(g))):
                # Games.csv is the odd one out in about 20 games: the players' points and the play-by-play agree with each other.
                ln = build_lines(gp, box_final[str(g)])
            if counted is not None:
                ln = counted[1]
            if ln is not None:
                lines[str(g)] = ln
        if kept is not None:
            for part, now in (("games", games), ("lines", lines)):
                for g, v in kept[part].items():
                    now.setdefault(g, v)  # a game only the second source has
            print("  corrected: " + ", ".join(f"{k} {len(v)} {v[:12]}" for k, v in changes.items()), flush=True)
        dropped = [0, 0]
        if args.cross and kept is None:
            sec = second_periods(Path(args.cross), yy)
            for g in list(set(lines) | set(games)):
                theirs = sec.get(g)
                if not theirs:
                    continue
                ln = lines.get(g)
                if ln is not None and any(i < len(ln) // 2 and theirs[i + 1] != (ln[2 * i], ln[2 * i + 1]) for i in range(len(ln) // 2) if i + 1 in theirs):
                    del lines[g]
                    dropped[0] += 1
                q = games.get(g)
                if q is not None and 3 in theirs and theirs[3] != (q[0], q[1]):
                    del games[g]
                    dropped[1] += 1
        season = season_id(int(yy))
        path = OUT / f"scores_{season}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=9) as fh:
            json.dump({"v": 1, "games": games, "lines": lines}, fh, separators=(",", ":"))
        ot = sum(1 for v in lines.values() if len(v) > 8)
        print(f"{season}: {len(games)}/{total} Q4 score lines, {len(lines)} line scores ({ot} with overtime), {path.stat().st_size // 1024} KB" + (f"; left out after the cross-check: {dropped[0]} line scores, {dropped[1]} Q4 scores" if args.cross and kept is None else ""), flush=True)


if __name__ == "__main__":
    main()
