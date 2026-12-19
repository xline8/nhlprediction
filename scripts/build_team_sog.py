#!/usr/bin/env python3
"""build_team_sog.py: extract per-team, per-game SOG from boxscore_raw.

Source: data/boxscore_raw/*.json (official NHL endpoint
/v1/gamecenter/{gameId}/boxscore: sog field in homeTeam/awayTeam).
Output: data/team_sog_all.csv (game_id, home_sog, away_sog): input to
the model v4 trailing SOG feature. Re-run after pulling new boxscores
(data/pull_goalies_starter.py) to refresh it.
"""

import csv
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "boxscore_raw")
OUT = os.path.join(DATA, "team_sog_all.csv")


def main():
    rows = {}
    for path in glob.glob(os.path.join(RAW, "*.json")):
        d = json.load(open(path))
        gid = int(d["id"])
        rows[gid] = (int(d["homeTeam"].get("sog", 0)), int(d["awayTeam"].get("sog", 0)))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "home_sog", "away_sog"])
        for gid in sorted(rows):
            w.writerow([gid, rows[gid][0], rows[gid][1]])
    print(f"{len(rows)} games -> {OUT}")


if __name__ == "__main__":
    main()
