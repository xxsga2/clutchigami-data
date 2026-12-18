"""Copy the rebuilt 2026-27 player files into players/ only when their CONTENT changed.

gzip.open writes the build time into each file's header, so the bytes differ on every run even with no new games;
comparing the decompressed JSON keeps the daily commit for days that really changed. Prints what it copied.
Usage (from the repo root): python scripts/players/publish_if_changed.py <season id, e.g. 2026_27>
"""
import gzip
import shutil
import sys
from pathlib import Path

season = sys.argv[1]
src = Path(__file__).resolve().parent / "out" / "players"
dst = Path(__file__).resolve().parents[2] / "players"
copied = 0
for kind in ("players", "box", "minutes", "scores"):
    new = src / f"{kind}_{season}.json.gz"
    if not new.exists():
        sys.exit(f"missing build output: {new}")
    old = dst / new.name
    if old.exists() and gzip.decompress(old.read_bytes()) == gzip.decompress(new.read_bytes()):
        continue
    shutil.copyfile(new, old)
    copied += 1
    print(f"updated {old.name}")
print(f"{copied} of 4 player files changed")
