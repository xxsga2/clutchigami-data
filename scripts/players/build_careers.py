"""Career starts before the play-by-play archive (1996-97), per NBA personId.

Reads PlayerStatistics.csv (the Kaggle box-score history, which goes back to 1946) and writes
scripts/out/players/careers.json.gz:  {"v": 1, "p": {"<personId>": [firstSeasonYear, gamesBefore1996_97]}}
for players who have at least one regular-season or playoff game before 1996-97 AND at least one
game from 1996-97 on. The site uses it only to say, honestly, that earlier seasons exist and are not
in the play-by-play archive. Nothing is estimated: the numbers are counted game rows.

    python -I scripts/build_careers.py <Kaggle folder with PlayerStatistics.csv>
"""
import csv
import gzip
import json
import sys
from pathlib import Path

PBP_START = '1996-10-01'  # the 1996-97 season is the first with play-by-play
KINDS = {'Regular Season', 'Playoffs'}


def season_year(date: str) -> int:
    y, m = int(date[:4]), int(date[5:7])
    return y if m >= 8 else y - 1


ACTIVITY = ('points', 'fieldGoalsAttempted', 'freeThrowsAttempted', 'reboundsTotal', 'assists', 'steals', 'blocks', 'turnovers', 'foulsPersonal', 'plusMinusPoints')


def played(row: dict) -> bool:
    """Recorded minutes or any stat: a box-score row with neither is not counted as a game."""
    def n(k: str) -> float:
        try:
            return float(row.get(k) or 0)
        except ValueError:
            return 0.0
    return n('numMinutes') > 0 or any(n(k) for k in ACTIVITY)


def main() -> None:
    src = Path(sys.argv[1]) / 'PlayerStatistics.csv'
    pre: dict[int, list] = {}
    later: set[int] = set()
    with open(src, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['gameType'] not in KINDS or not played(row):
                continue
            pid = int(row['personId'])
            d = row['gameDate'][:10]
            if d < PBP_START:
                e = pre.setdefault(pid, [season_year(d), 0])
                e[0] = min(e[0], season_year(d))
                e[1] += 1
            else:
                later.add(pid)
    out = {str(p): v for p, v in pre.items() if p in later}
    dest = Path(__file__).parent / 'out' / 'players' / 'careers.json.gz'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, 'wt', encoding='utf-8') as g:
        json.dump({'v': 1, 'p': out}, g, separators=(',', ':'))
    print(f'{len(out)} players with games before 1996-97 and in the play-by-play era -> {dest}')
    print('Jordan (893):', out.get('893'))


if __name__ == '__main__':
    main()
