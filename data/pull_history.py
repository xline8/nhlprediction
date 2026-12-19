#!/usr/bin/env python3
"""
pull_history.py — Perbesar dataset NHL dari API resmi NHL (gratis, tanpa key).

Tugas:
  1. Tarik jadwal mingguan (endpoint /v1/schedule/{tanggal}, satu panggilan =
     satu minggu) untuk tiga musim reguler penuh: 20232024, 20242025, 20252026.
     Simpan mentah per musim ke schedule_raw_{season}.json (dict start_date ->
     respons, mengikuti konvensi schedules_raw.json yang sudah ada).
  2. Tarik ringkasan tim per musim dari API statistik
     (api.nhle.com/stats/rest/en/team/{summary|powerplay|penaltykill}).
  3. Konsolidasi: gabung ketiga musim baru + data 2026-27 yang sudah ada
     (schedule_2026-10-*.json, schedules_raw.json di folder induk) menjadi
     games_all.csv — satu baris per laga REGULER (gameType=2) yang SUDAH
     SELESAI (gameState OFF/FINAL), deduplikasi per game_id.

Kolom games_all.csv:
  season, game_id, date_utc, home_abbrev, away_abbrev, home_goals_final,
  away_goals_final, ended_in (REG/OT/SO), reg_home_goals, reg_away_goals,
  winner (HOME/AWAY), venue, neutral_site (0/1)

ended_in diturunkan dari field gameOutcome.lastPeriodType pada respons API.
Cadangan bila field itu hilang: periodDescriptor.periodType, lalu jumlah
periode pada periodDescriptor.number (3=REG, 4=OT, 5=SO). Cara yang dipakai
dihitung dan dilaporkan di ringkasan akhir.
Gol regulasi: untuk laga yang berakhir OT/SO, gol regulasi pemenang =
gol final - 1 (gol penentu OT / gol shootout winner tercatat +1 di skor final).
neutral_site diambil dari field `neutralSite` pada respons API (ada di data).

Jalankan ulang: python3 pull_history.py
Penarikan mentah yang sudah ada di disk dipakai ulang (skip unduh) kecuali
--force diberikan.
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

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
API_WEB = "https://api-web.nhle.com/v1"
API_STATS = "https://api.nhle.com/stats/rest/en"

TARGET_SEASONS = {
    20232024: date(2023, 10, 1),
    20242025: date(2024, 10, 1),
    20252026: date(2025, 10, 1),
}
SEASON_SCAN_END = (4, 30)  # berhenti memindai sesudah 30 April
DELAY = 0.35  # jeda sopan antar panggilan (detik)

# ---------------------------------------------------------------------------
# HTTP helpers (akses langsung dulu; cadangan: HTTPS_PROXY bila diisi)
# ---------------------------------------------------------------------------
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
        # percobaan pertama langsung; berikutnya lewat proxy bila ada
        opener = urllib.request.build_opener()
        if attempt > 0:
            p = _proxy()
            if p:
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({"http": p, "https": p})
                )
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0 (nhl-history-pull)"}
        )
        try:
            with opener.open(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"gagal mengambil {url}: {last_err}")


# ---------------------------------------------------------------------------
# 1. Tarik jadwal mingguan per musim
# ---------------------------------------------------------------------------
def pull_season_schedule(season, start, force=False):
    out_path = os.path.join(HERE, f"schedule_raw_{season}.json")
    if os.path.exists(out_path) and not force:
        print(f"[{season}] schedule_raw sudah ada, lewati unduh: {out_path}")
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
        print(f"[{season}] {key}: {n_games} laga")
        if n_games == 0 and d >= date(start.year + 1, 4, 10):
            empty_streak_after_mid_april += 1
            if empty_streak_after_mid_april >= 2:
                print(f"[{season}] dua minggu kosong berturut-turut; berhenti.")
                break
        elif n_games > 0:
            empty_streak_after_mid_april = 0
        d += timedelta(days=7)
        time.sleep(DELAY)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(weeks, f)
    print(f"[{season}] tersimpan: {out_path} ({len(weeks)} minggu)")
    return weeks


# ---------------------------------------------------------------------------
# 2. Tarik ringkasan tim per musim (summary + powerplay + penaltykill)
# ---------------------------------------------------------------------------
def try_stats_endpoints(kind, season):
    """Coba beberapa bentuk parameter; kembalikan (resp, url) yang berhasil
    (punya 'data' dengan seasonId sesuai), atau (None, None)."""
    # CATATAN TERUKUR: bentuk ?seasonId= DIABAIKAN endpoint (mengembalikan
    # 50 baris lintas musim); bentuk cayenneExp yang benar-benar menyaring.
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
        except Exception as e:  # noqa: BLE001
            print(f"  [{kind} {season}] gagal {url[:80]}...: {e}")
            continue
        data = resp.get("data") if isinstance(resp, dict) else None
        # sah hanya bila SEMUA baris bermusim yang diminta dan jumlahnya
        # masuk akal untuk satu musim (32 tim).
        if (
            data
            and len(data) >= 30
            and all(int(r.get("seasonId", -1)) == season for r in data)
        ):
            return resp, url
        print(f"  [{kind} {season}] respons tanpa data musim ini dari {url[:80]}...")
        time.sleep(DELAY)
    return None, None


def pull_team_stats(season):
    results = {}
    for kind in ("summary", "powerplay", "penaltykill"):
        out_path = os.path.join(HERE, f"team_{kind}_{season}.json")
        if os.path.exists(out_path):
            print(f"[{season}] team_{kind} sudah ada, lewati: {out_path}")
            results[kind] = "sudah ada"
            continue
        resp, url = try_stats_endpoints(kind, season)
        if resp is None:
            print(f"[{season}] team_{kind}: TIDAK berhasil dari semua bentuk URL.")
            results[kind] = None
            continue
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(resp, f)
        print(f"[{season}] team_{kind}: {len(resp.get('data', []))} baris <- {url}")
        results[kind] = len(resp.get("data", []))
        time.sleep(DELAY)
    return results


# ---------------------------------------------------------------------------
# 3. Konsolidasi -> games_all.csv
# ---------------------------------------------------------------------------
def iter_games_from_response(resp):
    for day in resp.get("gameWeek", []):
        for g in day.get("games", []):
            yield g


def load_all_games():
    """Kembalikan dict game_id -> game dict mentah, dari semua sumber."""
    games = {}
    sources = []

    # musim-musim baru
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

    # data 2026-27 yang sudah ada: berkas mingguan tunggal
    for p in sorted(glob.glob(os.path.join(PARENT, "schedule_2026-10-*.json"))):
        with open(p, encoding="utf-8") as f:
            resp = json.load(f)
        n0 = len(games)
        for g in iter_games_from_response(resp):
            games[g["id"]] = g
        sources.append((p, len(games) - n0))

    # data 2026-27: dict start_date -> respons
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
        print(f"  sumber {os.path.basename(path)}: +{n} game_id unik berjalan")
    return games


def derive_ended_in(g):
    """Kembalikan (ended_in, cara)."""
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
    return None, "tidak ada penanda"


def consolidate():
    games = load_all_games()
    print(f"total game_id unik dari semua sumber: {len(games)}")

    rows = []
    stats = {
        "bukan_reguler": 0,
        "belum_selesai": 0,
        "skor_hilang": 0,
        "ended_in_cara": {},
        "ended_in_tak_diketahui": 0,
    }
    for gid, g in games.items():
        if g.get("gameType") != 2:
            stats["bukan_reguler"] += 1
            continue
        if g.get("gameState") not in ("OFF", "FINAL"):
            stats["belum_selesai"] += 1
            continue
        home, away = g.get("homeTeam") or {}, g.get("awayTeam") or {}
        hs, as_ = home.get("score"), away.get("score")
        if hs is None or as_ is None:
            stats["skor_hilang"] += 1
            continue
        ended_in, cara = derive_ended_in(g)
        stats["ended_in_cara"][cara] = stats["ended_in_cara"].get(cara, 0) + 1
        if ended_in is None:
            stats["ended_in_tak_diketahui"] += 1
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
    print(f"tertulis: {out_csv} ({len(rows)} baris)")
    return rows, stats


# ---------------------------------------------------------------------------
def main():
    force = "--force" in sys.argv
    team_stats_results = {}
    for season, start in TARGET_SEASONS.items():
        pull_season_schedule(season, start, force=force)
        team_stats_results[season] = pull_team_stats(season)

    rows, cstats = consolidate()

    print("\n=== RINGKASAN KONSOLIDASI (dari data mentah) ===")
    print(json.dumps(cstats, indent=1, ensure_ascii=False))
    print("team stats:", json.dumps(team_stats_results, ensure_ascii=False))
    print(f"baris games_all.csv: {len(rows)}")


if __name__ == "__main__":
    main()
