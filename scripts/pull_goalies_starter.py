#!/usr/bin/env python3
"""
pull_goalies_starter.py: Backfill NHL boxscores for every game in games_all.csv.

Purpose (follow-up step from WOW cycle 1 of the learning loop, approved by the user on 2026-11-13):
  - For each game_id in data/games_all.csv, pull
    https://api-web.nhle.com/v1/gamecenter/{gameId}/boxscore
    directly, or via HTTPS_PROXY if that environment variable is set.
  - Save the raw JSON to data/boxscore_raw/{game_id}.json (resumable: files
    that already exist are skipped) so GSAx etc. can be derived later without
    pulling again.
  - Extract data/goalies_starter.csv: one row per goalie per game with the
    starter flag, TOI, shotsAgainst, saves, goalsAgainst, savePctg, and
    splits by strength (even-strength / power-play / shorthanded) when available.

Run from the repo root:
  python scripts/pull_goalies_starter.py
Optional proxy via the HTTPS_PROXY environment variable.
"""

import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA, "boxscore_raw")
GAMES_CSV = os.path.join(DATA, "games_all.csv")
OUT_CSV = os.path.join(DATA, "goalies_starter.csv")
API = "https://api-web.nhle.com/v1/gamecenter/{gid}/boxscore"

PROXY = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
HEADERS = {"User-Agent": "Mozilla/5.0"}
WORKERS = 14


def fetch_one(gid):
    path = os.path.join(RAW_DIR, f"{gid}.json")
    if os.path.exists(path):
        return gid, "cached"
    for attempt in range(3):
        try:
            with httpx.Client(proxy=PROXY, headers=HEADERS, timeout=30) as c:
                r = c.get(API.format(gid=gid))
            if r.status_code == 200:
                with open(path, "w") as f:
                    f.write(r.text)
                return gid, "ok"
            if r.status_code == 404:
                return gid, "404"
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return gid, "fail"


STRENGTH_KEYS = {
    "evenStrengthShotsAgainst": "es",  # string "saves/shotsAgainst"
    "evenStrengthGoalsAgainst": "es_ga",
    "powerPlayShotsAgainst": "pp",
    "powerPlayGoalsAgainst": "pp_ga",
    "shorthandedShotsAgainst": "sh",
    "shorthandedGoalsAgainst": "sh_ga",
}


def split_pair(v):
    """'21/23' -> (saves=21, shots_against=23); missing -> (None, None)."""
    if isinstance(v, str) and "/" in v:
        s, sa = v.split("/", 1)
        try:
            return int(s), int(sa)
        except ValueError:
            return None, None
    return None, None


def extract():
    games = {}
    with open(GAMES_CSV) as f:
        for row in csv.DictReader(f):
            games[int(row["game_id"])] = row
    rows, missing = [], 0
    for gid, g in sorted(games.items()):
        path = os.path.join(RAW_DIR, f"{gid}.json")
        if not os.path.exists(path):
            missing += 1
            continue
        with open(path) as f:
            bx = json.load(f)
        pbs = bx.get("playerByGameStats") or {}
        for side, team_key in (("home", "homeTeam"), ("away", "awayTeam")):
            team = pbs.get(team_key) or {}
            abbrev = g["home_abbrev"] if side == "home" else g["away_abbrev"]
            for gl in team.get("goalies") or []:
                nm = gl.get("name")
                name = nm.get("default") if isinstance(nm, dict) else nm
                row = {
                    "game_id": gid,
                    "season": g["season"],
                    "date_utc": g["date_utc"],
                    "side": side,
                    "team_abbrev": abbrev,
                    "player_id": gl.get("playerId"),
                    "name": name,
                    "starter": 1 if gl.get("starter") else 0,
                    "toi": gl.get("toi"),
                    "shots_against": gl.get("shotsAgainst"),
                    "saves": gl.get("saves"),
                    "goals_against": gl.get("goalsAgainst"),
                    "save_pctg": gl.get("savePctg"),
                    "decision": gl.get("decision") or "",
                }
                for src, dst in STRENGTH_KEYS.items():
                    if dst.endswith("_ga"):
                        row[dst] = gl.get(src)
                    else:
                        sv, sa = split_pair(gl.get(src))
                        row[dst + "_saves"] = sv
                        row[dst + "_sa"] = sa
                rows.append(row)
    fields = [
        "game_id",
        "season",
        "date_utc",
        "side",
        "team_abbrev",
        "player_id",
        "name",
        "starter",
        "toi",
        "shots_against",
        "saves",
        "goals_against",
        "save_pctg",
        "decision",
        "es_saves",
        "es_sa",
        "es_ga",
        "pp_saves",
        "pp_sa",
        "pp_ga",
        "sh_saves",
        "sh_sa",
        "sh_ga",
    ]
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows), missing


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(GAMES_CSV) as f:
        gids = [int(r["game_id"]) for r in csv.DictReader(f)]
    print(f"total games: {len(gids)}", flush=True)
    counts = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch_one, gid): gid for gid in gids}
        done = 0
        for fut in as_completed(futs):
            _, status = fut.result()
            counts[status] = counts.get(status, 0) + 1
            done += 1
            if done % 500 == 0:
                print(f"{done}/{len(gids)}  {counts}  {time.time() - t0:.0f}s", flush=True)
    print(f"download complete: {counts}  {time.time() - t0:.0f}s", flush=True)
    n_rows, missing = extract()
    print(
        f"goalies_starter.csv: {n_rows} goalie rows; games without a boxscore: {missing}",
        flush=True,
    )


if __name__ == "__main__":
    main()
