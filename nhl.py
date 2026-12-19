#!/usr/bin/env python3
"""Interactive menu for the NHL model.

Run:  python nhl.py
Then pick a menu number. Schedule pulls, data updates, model runs,
and result display happen automatically.

Direct commands also work:
  python nhl.py today
  python nhl.py tomorrow
  python nhl.py date 2026-12-20
  python nhl.py update
  python nhl.py results
"""

import json
import os
import subprocess
import sys
import urllib.request
from datetime import UTC, date, datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
API = "https://api-web.nhle.com/v1"
WIB = timezone(timedelta(hours=7))
TEAMS = [
    "ANA",
    "BOS",
    "BUF",
    "CAR",
    "CBJ",
    "CGY",
    "CHI",
    "COL",
    "DAL",
    "DET",
    "EDM",
    "FLA",
    "LAK",
    "MIN",
    "MTL",
    "NJD",
    "NSH",
    "NYI",
    "NYR",
    "OTT",
    "PHI",
    "PIT",
    "SEA",
    "SJS",
    "STL",
    "TBL",
    "TOR",
    "UTA",
    "VAN",
    "VGK",
    "WPG",
    "WSH",
]


def fetch_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"https": proxy} if proxy else {})
    )
    with opener.open(req, timeout=30) as resp:
        return json.load(resp)


def fixtures_for(day):
    """Games on a given US date, from the official NHL schedule."""
    payload = fetch_json(f"{API}/schedule/{day.isoformat()}")
    for entry in payload.get("gameWeek", []):
        if entry["date"] == day.isoformat():
            return [
                {
                    "away": g["awayTeam"]["abbrev"],
                    "home": g["homeTeam"]["abbrev"],
                    "utc": g["startTimeUTC"],
                    "id": g["id"],
                }
                for g in entry["games"]
            ]
    return []


def pull_club_stats():
    """Goalie stats for every team, saved as club_stats_raw.json."""
    club = {}
    for team in TEAMS:
        club[team] = fetch_json(f"{API}/club-stats/{team}/now")
    path = os.path.join(ROOT, "club_stats_raw.json")
    with open(path, "w") as f:
        json.dump(club, f)
    return path


def data_ready():
    needed = ["games_all.csv", "team_sog_all.csv", "team_summary_asof_all.json"]
    return all(os.path.exists(os.path.join(DATA, name)) for name in needed)


def run_step(label, script):
    print(f"\n{label} ...", flush=True)
    result = subprocess.run([sys.executable, os.path.join(ROOT, script)], cwd=ROOT)
    if result.returncode != 0:
        print(f"Failed: {label}. Check your internet connection and try again.")
        return False
    return True


def update_data():
    print("Downloading the latest NHL data. This can take a few minutes.")
    steps = [
        ("1/5 Schedule and game results", "scripts/pull_history.py"),
        ("2/5 Weekly team summaries", "scripts/pull_asof_snapshots.py"),
        ("3/5 Boxscores", "scripts/pull_goalies_starter.py"),
        ("4/5 Team shots data", "scripts/build_team_sog.py"),
    ]
    for label, script in steps:
        if not run_step(label, script):
            return False
    print("\n5/5 Goalie stats ...", flush=True)
    try:
        pull_club_stats()
    except Exception as exc:
        print(f"Failed to fetch goalie stats: {exc}")
        return False
    print("\nData updated.")
    return True


def wib_time(utc_text):
    moment = datetime.fromisoformat(utc_text.replace("Z", "+00:00"))
    return moment.astimezone(WIB).strftime("%d %b %H.%M")


def show_results(path=None):
    path = path or os.path.join(ROOT, "model_v4_out.json")
    if not os.path.exists(path):
        print("No results yet. Run a prediction first.")
        return False
    with open(path) as f:
        out = json.load(f)
    games = sorted(out["today"], key=lambda g: g["recommendation"]["p"], reverse=True)
    print("\nPredictions, sorted by probability:")
    print("Take a pick only if the odds are above Min Odds. Skip it below.\n")
    for i, game in enumerate(games, 1):
        rec = game["recommendation"]
        tag = "  TOP PICK" if i == 1 else ""
        print(f"{i}. {game['home']} vs {game['away']}  ({wib_time(game['utc'])} WIB){tag}")
        print(f"   Pick: {rec['pick']}")
        print(f"   Probability: {rec['p'] * 100:.0f}%  |  Min Odds: {rec['fair']:.2f}")
        print(
            f"   {game['home']} win: {game['p_ml_v4'] * 100:.0f}%  |  "
            f"Expected goals: {game['lam_final']['h']:.1f} - {game['lam_final']['a']:.1f}"
        )
    print("\nNote: model probabilities run about 1-2 points overconfident.")
    return True


def predict(day):
    if not data_ready():
        print("No data on this computer yet.")
        answer = input("Download data now? (y/n) ").strip().lower()
        if answer != "y":
            print("Cancelled. Use the Update data menu when ready.")
            return False
        if not update_data():
            return False
    print(f"\nFetching schedule for {day.isoformat()} ...", flush=True)
    try:
        fixtures = fixtures_for(day)
    except Exception as exc:
        print(f"Failed to fetch schedule: {exc}")
        return False
    if not fixtures:
        print(f"No NHL games on {day.isoformat()}.")
        return False
    print(f"{len(fixtures)} games. Fetching goalie stats ...", flush=True)
    try:
        pull_club_stats()
    except Exception as exc:
        print(f"Failed to fetch goalie stats: {exc}")
        return False
    fixtures_path = os.path.join(ROOT, "fixtures.json")
    with open(fixtures_path, "w") as f:
        json.dump(fixtures, f, indent=1)
    print("Running the model, about 15 seconds ...", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "models/model_v4.py"),
            "--date",
            day.isoformat(),
            "--fixtures",
            fixtures_path,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print("The model failed to run. Last output:")
        print((result.stdout + result.stderr)[-800:])
        print("Try the Update data menu, then run again.")
        return False
    return show_results()


def check_dependencies():
    missing = []
    for module in ("numpy", "scipy", "httpx"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    if missing:
        print("Missing components:", ", ".join(missing))
        print("Run this once:")
        print(f"  {sys.executable} -m pip install -r requirements.txt")
        return False
    return True


def menu():
    print("=" * 44)
    print("  NHL PREDICTION")
    print("  NHL game predictions")
    print("=" * 44)
    while True:
        print("\nMenu:")
        print("  1. Predict today's games")
        print("  2. Predict tomorrow's games")
        print("  3. Predict another date")
        print("  4. Update data")
        print("  5. Show last results")
        print("  0. Exit")
        choice = input("\nChoice: ").strip()
        today_us = (datetime.now(UTC) - timedelta(hours=12)).date()
        if choice == "1":
            predict(today_us)
        elif choice == "2":
            predict(today_us + timedelta(days=1))
        elif choice == "3":
            text = input("Date (format 2026-12-20): ").strip()
            try:
                predict(date.fromisoformat(text))
            except ValueError:
                print("Wrong date format. Example: 2026-12-20")
        elif choice == "4":
            update_data()
        elif choice == "5":
            show_results()
        elif choice == "0":
            print("Bye.")
            return
        else:
            print("Unknown choice. Enter a number from 0 to 5.")


def main(argv):
    if not check_dependencies():
        return 1
    today_us = (datetime.now(UTC) - timedelta(hours=12)).date()
    if not argv:
        menu()
        return 0
    command = argv[0]
    if command == "today":
        return 0 if predict(today_us) else 1
    if command == "tomorrow":
        return 0 if predict(today_us + timedelta(days=1)) else 1
    if command == "date" and len(argv) == 2:
        try:
            day = date.fromisoformat(argv[1])
        except ValueError:
            print("Wrong date format. Example: python nhl.py date 2026-12-20")
            return 1
        return 0 if predict(day) else 1
    if command == "update":
        return 0 if update_data() else 1
    if command == "results":
        return 0 if show_results() else 1
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
