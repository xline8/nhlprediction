#!/usr/bin/env python3
"""
pull_history.py: Grow the NHL dataset from the official NHL API (free, no key).

Tasks:
  1. Pull the weekly schedule (endpoint /v1/schedule/{date}, one call =
     one week) for three full regular seasons: 20232024, 20242025, 20252026.
     Save the raw data per season to schedule_raw_{season}.json (dict start_date ->
     response, following the existing schedules_raw.json convention).
  2. Pull per-season team summaries from the stats API
     (api.nhle.com/stats/rest/en/team/{summary|powerplay|penaltykill}).
  3. Consolidation: merge the three new seasons + the existing 2026-27 data
     (schedule_2026-10-*.json, schedules_raw.json in the parent folder) into
     games_all.csv: one row per REGULAR-season game (gameType=2) that is
     FINISHED (gameState OFF/FINAL), deduplicated by game_id.

games_all.csv columns:
  season, game_id, date_utc, home_abbrev, away_abbrev, home_goals_final,
  away_goals_final, ended_in (REG/OT/SO), reg_home_goals, reg_away_goals,
  winner (HOME/AWAY), venue, neutral_site (0/1)

ended_in is derived from the gameOutcome.lastPeriodType field in the API response.
Fallbacks if that field is missing: periodDescriptor.periodType, then the period
count in periodDescriptor.number (3=REG, 4=OT, 5=SO). The method used is
counted and reported in the final summary.
Regulation goals: for games ending in OT/SO, the winner's regulation goals =
final goals - 1 (the OT winner / shootout winner is recorded as +1 in the final score).
neutral_site is taken from the `neutralSite` field in the API response (present in the data).

Re-run: python3 pull_history.py
Raw pulls already on disk are reused (download skipped) unless
--force is given.
"""

import csv
import glob
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(PARENT, "data")
os.makedirs(HERE, exist_ok=True)
API_WEB = "https://api-web.nhle.com/v1"
API_STATS = "https://api.nhle.com/stats/rest/en"

TARGET_SEASONS = {
    20232024: date(2023, 10, 1),
    20242025: date(2024, 10, 1),
    20252026: date(2025, 10, 1),
}
SEASON_SCAN_END = (4, 30)  # stop scanning after 30 April
DELAY = 0.35  # polite delay between calls (seconds)

# HTTP helpers (direct access first; fallback: HTTPS_PROXY if set)
_proxy_url = None
_proxy_tried = False


def _proxy():
    global _proxy_url, _proxy_tried
    if not _proxy_tried:
        _proxy_tried = True
        _proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    return _proxy_url


def fetch_json(url, retries=3):
    last_err = None
    for attempt in range(retries):
        # first attempt direct; subsequent attempts via proxy if available
        opener = urllib.request.build_opener()
        if attempt > 0:
            p = _proxy()
            if p:
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": p, "https": p})
                )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (nhl-history-pull)"})
        try:
            with opener.open(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


# 1. Pull the weekly schedule per season
def pull_season_schedule(season, start, force=False):
    out_path = os.path.join(HERE, f"schedule_raw_{season}.json")
    if os.path.exists(out_path) and not force:
        print(f"[{season}] schedule_raw already exists, skipping download: {out_path}")
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    weeks = {}
    d = start
    end_limit = date(start.year + 1, *SEASON_SCAN_END)
    empty_streak_after_mid_april = 0
    while d <= end_limit:
        key = d.isoformat()
        resp = fetch_json(f"{API_WEB}/schedule/{key}")
        weeks[key] = resp
        n_games = sum(len(day.get("games", [])) for day in resp.get("gameWeek", []))
        print(f"[{season}] {key}: {n_games} games")
        if n_games == 0 and d >= date(start.year + 1, 4, 10):
            empty_streak_after_mid_april += 1
            if empty_streak_after_mid_april >= 2:
                print(f"[{season}] two empty weeks in a row; stopping.")
                break
        elif n_games > 0:
            empty_streak_after_mid_april = 0
        d += timedelta(days=7)
        time.sleep(DELAY)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(weeks, f)
    print(f"[{season}] saved: {out_path} ({len(weeks)} weeks)")
    return weeks


# 2. Pull per-season team summaries (summary + powerplay + penaltykill)
def try_stats_endpoints(kind, season):
    """Try several parameter forms; return the (resp, url) that works
    (has 'data' with a matching seasonId), or (None, None)."""
    # MEASURED NOTE: the ?seasonId= form is IGNORED by the endpoint (returns
    # 50 rows across seasons); the cayenneExp form is what actually filters.
    candidates = [
        f"{API_STATS}/team/{kind}?limit=-1&cayenneExp="
        + urllib.parse.quote(f"seasonId={season} and gameTypeId=2"),
        f"{API_STATS}/team/{kind}?limit=-1&cayenneExp="
        + urllib.parse.quote(f"gameTypeId=2 and seasonId={season}"),
        f"{API_STATS}/team/{kind}?seasonId={season}",
    ]
    for url in candidates:
        try:
            resp = fetch_json(url)
        except Exception as e:
            print(f"  [{kind} {season}] failed {url[:80]}...: {e}")
            continue
        data = resp.get("data") if isinstance(resp, dict) else None
        # valid only if ALL rows are for the requested season and the count
        # makes sense for one season (32 teams).
        if data and len(data) >= 30 and all(int(r.get("seasonId", -1)) == season for r in data):
            return resp, url
        print(f"  [{kind} {season}] response with no data for this season from {url[:80]}...")
        time.sleep(DELAY)
    return None, None


def pull_team_stats(season):
    results = {}
    for kind in ("summary", "powerplay", "penaltykill"):
        out_path = os.path.join(HERE, f"team_{kind}_{season}.json")
        if os.path.exists(out_path):
            print(f"[{season}] team_{kind} already exists, skipping: {out_path}")
            results[kind] = "already exists"
            continue
        resp, url = try_stats_endpoints(kind, season)
        if resp is None:
            print(f"[{season}] team_{kind}: did NOT succeed with any URL form.")
            results[kind] = None
            continue
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(resp, f)
        print(f"[{season}] team_{kind}: {len(resp.get('data', []))} rows <- {url}")
        results[kind] = len(resp.get("data", []))
        time.sleep(DELAY)
    return results


# 3. Consolidation -> games_all.csv
def iter_games_from_response(resp):
    for day in resp.get("gameWeek", []):
        yield from day.get("games", [])


def load_all_games():
    """Return a dict of game_id -> raw game dict, from all sources."""
    games = {}
    sources = []

    # the new seasons
    for season in TARGET_SEASONS:
        p = os.path.join(HERE, f"schedule_raw_{season}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                weeks = json.load(f)
            n0 = len(games)
            for resp in weeks.values():
                for g in iter_games_from_response(resp):
                    games[g["id"]] = g
            sources.append((p, len(games) - n0))

    # existing 2026-27 data: single weekly files
    for p in sorted(glob.glob(os.path.join(PARENT, "schedule_2026-10-*.json"))):
        with open(p, encoding="utf-8") as f:
            resp = json.load(f)
        n0 = len(games)
        for g in iter_games_from_response(resp):
            games[g["id"]] = g
        sources.append((p, len(games) - n0))

    # 2026-27 data: dict start_date -> response
    p = os.path.join(PARENT, "schedules_raw.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            weeks = json.load(f)
        n0 = len(games)
        for resp in weeks.values():
            for g in iter_games_from_response(resp):
                games[g["id"]] = g
        sources.append((p, len(games) - n0))

    for path, n in sources:
        print(f"  source {os.path.basename(path)}: +{n} unique game_ids so far")
    return games


def derive_ended_in(g):
    """Return (ended_in, method)."""
    outcome = (g.get("gameOutcome") or {}).get("lastPeriodType")
    if outcome in ("REG", "OT", "SO"):
        return outcome, "gameOutcome.lastPeriodType"
    pd = g.get("periodDescriptor") or {}
    ptype = pd.get("periodType")
    if ptype in ("REG", "OT", "SO"):
        return ptype, "periodDescriptor.periodType"
    num = pd.get("number")
    if num == 3:
        return "REG", "periodDescriptor.number=3"
    if num == 4:
        return "OT", "periodDescriptor.number=4"
    if num and num >= 5:
        return "SO", "periodDescriptor.number>=5"
    return None, "no marker"


def consolidate():
    games = load_all_games()
    print(f"total unique game_ids from all sources: {len(games)}")

    rows = []
    stats = {
        "not_regular": 0,
        "not_finished": 0,
        "missing_score": 0,
        "ended_in_method": {},
        "ended_in_unknown": 0,
    }
    for gid, g in games.items():
        if g.get("gameType") != 2:
            stats["not_regular"] += 1
            continue
        if g.get("gameState") not in ("OFF", "FINAL"):
            stats["not_finished"] += 1
            continue
        home, away = g.get("homeTeam") or {}, g.get("awayTeam") or {}
        hs, as_ = home.get("score"), away.get("score")
        if hs is None or as_ is None:
            stats["missing_score"] += 1
            continue
        ended_in, cara = derive_ended_in(g)
        stats["ended_in_method"][cara] = stats["ended_in_method"].get(cara, 0) + 1
        if ended_in is None:
            stats["ended_in_unknown"] += 1
            continue
        winner = "HOME" if hs > as_ else "AWAY"
        reg_h, reg_a = hs, as_
        if ended_in in ("OT", "SO"):
            if winner == "HOME":
                reg_h = hs - 1
            else:
                reg_a = as_ - 1
        venue = (g.get("venue") or {}).get("default", "")
        rows.append(
            {
                "season": g.get("season"),
                "game_id": gid,
                "date_utc": g.get("startTimeUTC", ""),
                "home_abbrev": home.get("abbrev", ""),
                "away_abbrev": away.get("abbrev", ""),
                "home_goals_final": hs,
                "away_goals_final": as_,
                "ended_in": ended_in,
                "reg_home_goals": reg_h,
                "reg_away_goals": reg_a,
                "winner": winner,
                "venue": venue,
                "neutral_site": 1 if g.get("neutralSite") else 0,
            }
        )

    rows.sort(key=lambda r: (r["date_utc"], r["game_id"]))
    out_csv = os.path.join(HERE, "games_all.csv")
    cols = [
        "season",
        "game_id",
        "date_utc",
        "home_abbrev",
        "away_abbrev",
        "home_goals_final",
        "away_goals_final",
        "ended_in",
        "reg_home_goals",
        "reg_away_goals",
        "winner",
        "venue",
        "neutral_site",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"written: {out_csv} ({len(rows)} rows)")
    return rows, stats


def main():
    force = "--force" in sys.argv
    team_stats_results = {}
    for season, start in TARGET_SEASONS.items():
        pull_season_schedule(season, start, force=force)
        team_stats_results[season] = pull_team_stats(season)

    rows, cstats = consolidate()

    print("\n=== CONSOLIDATION SUMMARY (from raw data) ===")
    print(json.dumps(cstats, indent=1, ensure_ascii=False))
    print("team stats:", json.dumps(team_stats_results, ensure_ascii=False))
    print(f"games_all.csv rows: {len(rows)}")


if __name__ == "__main__":
    main()
