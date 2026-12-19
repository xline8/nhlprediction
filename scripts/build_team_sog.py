#!/usr/bin/env python3
"""build_team_sog.py: ekstrak SOG per tim per laga dari boxscore_raw.

Sumber: data/boxscore_raw/*.json (endpoint resmi NHL
/v1/gamecenter/{gameId}/boxscore: field sog di homeTeam/awayTeam).
Keluaran: data/team_sog_all.csv (game_id, home_sog, away_sog): input
fitur SOG trailing model v4. Jalankan ulang sesudah pull boxscore baru
(data/pull_goalies_starter.py) untuk memperbarui.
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
    print(f"{len(rows)} laga -> {OUT}")


if __name__ == "__main__":
    main()
