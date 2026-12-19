#!/usr/bin/env python3
"""
Tarik snapshot ringkasan tim kumulatif (as-of) dari API statistik NHL untuk
musim 2023-24 s/d 2026-27, pada tanggal cutoff mingguan.

Endpoint: api.nhle.com/stats/rest/en/team/summary dengan
cayenneExp = seasonId=<S> and gameTypeId=2 and gameDate<='<cutoff>'
(terverifikasi: mengembalikan statistik kumulatif sampai tanggal itu).

Keluaran: data/team_summary_asof_all.json
  { "<cutoff YYYY-MM-DD>": { "<ABBREV>": {gamesPlayed, goalsAgainst,
      shotsAgainstPerGame, shotsForPerGame, goalsFor}, ... }, ... }
"""

import json
import os
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import date, timedelta

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
OUT = BASE + "data/team_summary_asof_all.json"
os.makedirs(BASE + "data", exist_ok=True)

NAME2AB = {
    "Anaheim Ducks": "ANA",
    "Arizona Coyotes": "ARI",
    "Boston Bruins": "BOS",
    "Buffalo Sabres": "BUF",
    "Calgary Flames": "CGY",
    "Carolina Hurricanes": "CAR",
    "Chicago Blackhawks": "CHI",
    "Colorado Avalanche": "COL",
    "Columbus Blue Jackets": "CBJ",
    "Dallas Stars": "DAL",
    "Detroit Red Wings": "DET",
    "Edmonton Oilers": "EDM",
    "Florida Panthers": "FLA",
    "Los Angeles Kings": "LAK",
    "Minnesota Wild": "MIN",
    "Montreal Canadiens": "MTL",
    "Nashville Predators": "NSH",
    "New Jersey Devils": "NJD",
    "New York Islanders": "NYI",
    "New York Rangers": "NYR",
    "Ottawa Senators": "OTT",
    "Philadelphia Flyers": "PHI",
    "Pittsburgh Penguins": "PIT",
    "San Jose Sharks": "SJS",
    "Seattle Kraken": "SEA",
    "St. Louis Blues": "STL",
    "Tampa Bay Lightning": "TBL",
    "Toronto Maple Leafs": "TOR",
    "Utah Hockey Club": "UTA",
    "Utah Mammoth": "UTA",
    "Vancouver Canucks": "VAN",
    "Vegas Golden Knights": "VGK",
    "Washington Capitals": "WSH",
    "Winnipeg Jets": "WPG",
}


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


NAME2AB = {norm(k): v for k, v in NAME2AB.items()}

SEASONS = {  # (seasonId, first game UTC date, last game UTC date)
    20232024: (date(2023, 10, 10), date(2024, 4, 19)),
    20242025: (date(2024, 10, 4), date(2025, 4, 18)),
    20252026: (date(2025, 10, 7), date(2026, 4, 17)),
    20262027: (date(2026, 10, 5), date(2026, 11, 12)),
}


def fetch(season_id, cutoff):
    exp = f"seasonId={season_id} and gameTypeId=2 and gameDate<='{cutoff.isoformat()}'"
    url = (
        "https://api.nhle.com/stats/rest/en/team/summary?limit=-1&cayenneExp="
        + urllib.parse.quote(exp)
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)["data"]


def main():
    try:
        out = json.load(open(OUT))
    except FileNotFoundError:
        out = {}
    for sid, (d0, d1) in SEASONS.items():
        c = d0 - timedelta(days=3)
        while c <= d1:
            key = c.isoformat()
            if key not in out:
                rows = fetch(sid, c)
                if not rows:
                    print(
                        f"{sid} cutoff {key}: kosong (belum ada laga), dilewati",
                        flush=True,
                    )
                    c += timedelta(days=7)
                    continue
                snap = {}
                for r in rows:
                    ab = NAME2AB.get(norm(r["teamFullName"]))
                    assert ab, r["teamFullName"]
                    snap[ab] = {
                        "gamesPlayed": r["gamesPlayed"],
                        "goalsAgainst": r["goalsAgainst"],
                        "goalsFor": r["goalsFor"],
                        "shotsAgainstPerGame": r["shotsAgainstPerGame"],
                        "shotsForPerGame": r["shotsForPerGame"],
                    }
                out[key] = snap
                print(
                    f"{sid} cutoff {key}: {len(snap)} tim, "
                    f"GP maks {max(s['gamesPlayed'] for s in snap.values())}",
                    flush=True,
                )
                json.dump(out, open(OUT, "w"))
                time.sleep(0.15)
            c += timedelta(days=7)
    print("total snapshot:", len(out))


if __name__ == "__main__":
    main()
