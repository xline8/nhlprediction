#!/usr/bin/env python3
"""Menu sederhana untuk memakai model NHL tanpa pengetahuan teknis.

Jalankan:  python nhl.py
Lalu pilih menu dengan angka. Semua langkah teknis (tarik jadwal,
tarik data, jalankan model, tampilkan hasil) dikerjakan otomatis.

Perintah langsung juga bisa:
  python nhl.py hari-ini
  python nhl.py besok
  python nhl.py tanggal 2026-12-20
  python nhl.py update
  python nhl.py hasil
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
    """Daftar laga pada tanggal US tertentu, dari jadwal resmi NHL."""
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
    """Statistik kiper semua tim, disimpan sebagai club_stats_raw.json."""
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
        print(f"Gagal: {label}. Periksa koneksi internet, lalu coba lagi.")
        return False
    return True


def update_data():
    print("Mengunduh data terbaru dari NHL. Ini bisa memakan beberapa menit.")
    steps = [
        ("1/5 Jadwal dan hasil laga", "scripts/pull_history.py"),
        ("2/5 Ringkasan tim mingguan", "scripts/pull_asof_snapshots.py"),
        ("3/5 Boxscore tiap laga", "scripts/pull_goalies_starter.py"),
        ("4/5 Data tembakan per tim", "scripts/build_team_sog.py"),
    ]
    for label, script in steps:
        if not run_step(label, script):
            return False
    print("\n5/5 Statistik kiper ...", flush=True)
    try:
        pull_club_stats()
    except Exception as exc:
        print(f"Gagal mengambil statistik kiper: {exc}")
        return False
    print("\nData selesai diperbarui.")
    return True


def wib_time(utc_text):
    moment = datetime.fromisoformat(utc_text.replace("Z", "+00:00"))
    return moment.astimezone(WIB).strftime("%d %b %H.%M")


def show_results(path=None):
    path = path or os.path.join(ROOT, "model_v4_out.json")
    if not os.path.exists(path):
        print("Belum ada hasil. Pilih menu prediksi dulu.")
        return False
    with open(path) as f:
        out = json.load(f)
    games = sorted(out["today"], key=lambda g: g["recommendation"]["p"], reverse=True)
    print("\nHasil prediksi (urut peluang terbesar):")
    print("Ambil hanya jika odds di atas Min Odds. Lewati jika di bawah.\n")
    for i, game in enumerate(games, 1):
        rec = game["recommendation"]
        tag = "  TOP PICK" if i == 1 else ""
        print(f"{i}. {game['home']} vs {game['away']}  ({wib_time(game['utc'])} WIB){tag}")
        print(f"   Pick: {rec['pick']}")
        print(f"   Peluang: {rec['p'] * 100:.0f}%  |  Min Odds: {rec['fair']:.2f}")
        print(
            f"   Menang {game['home']}: {game['p_ml_v4'] * 100:.0f}%  |  "
            f"Perkiraan gol: {game['lam_final']['h']:.1f} - {game['lam_final']['a']:.1f}"
        )
    print("\nCatatan: peluang model cenderung sekitar 1-2 poin terlalu percaya diri.")
    return True


def predict(day):
    if not data_ready():
        print("Data belum ada di komputer ini.")
        answer = input("Unduh data sekarang? (y/n) ").strip().lower()
        if answer != "y":
            print("Dibatalkan. Pilih menu Update Data bila siap.")
            return False
        if not update_data():
            return False
    print(f"\nMengambil jadwal {day.isoformat()} ...", flush=True)
    try:
        fixtures = fixtures_for(day)
    except Exception as exc:
        print(f"Gagal mengambil jadwal: {exc}")
        return False
    if not fixtures:
        print(f"Tidak ada laga NHL pada {day.isoformat()}.")
        return False
    print(f"Ada {len(fixtures)} laga. Mengambil statistik kiper ...", flush=True)
    try:
        pull_club_stats()
    except Exception as exc:
        print(f"Gagal mengambil statistik kiper: {exc}")
        return False
    fixtures_path = os.path.join(ROOT, "fixtures.json")
    with open(fixtures_path, "w") as f:
        json.dump(fixtures, f, indent=1)
    print("Menjalankan model, sekitar 15 detik ...", flush=True)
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
        print("Model gagal jalan. Pesan terakhir:")
        print((result.stdout + result.stderr)[-800:])
        print("Coba menu Update Data, lalu ulangi.")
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
        print("Ada komponen yang belum terpasang:", ", ".join(missing))
        print("Jalankan perintah ini sekali saja:")
        print(f"  {sys.executable} -m pip install -r requirements.txt")
        return False
    return True


def menu():
    print("=" * 44)
    print("  NHL PREDICTION")
    print("  Prediksi laga NHL, tanpa ribet")
    print("=" * 44)
    while True:
        print("\nPilih menu:")
        print("  1. Prediksi laga hari ini")
        print("  2. Prediksi laga besok")
        print("  3. Prediksi tanggal lain")
        print("  4. Update data")
        print("  5. Lihat hasil terakhir")
        print("  0. Keluar")
        choice = input("\nNomor pilihan: ").strip()
        today_us = (datetime.now(UTC) - timedelta(hours=12)).date()
        if choice == "1":
            predict(today_us)
        elif choice == "2":
            predict(today_us + timedelta(days=1))
        elif choice == "3":
            text = input("Tanggal (format 2026-12-20): ").strip()
            try:
                predict(date.fromisoformat(text))
            except ValueError:
                print("Format tanggal salah. Contoh yang benar: 2026-12-20")
        elif choice == "4":
            update_data()
        elif choice == "5":
            show_results()
        elif choice == "0":
            print("Sampai jumpa.")
            return
        else:
            print("Pilihan tidak dikenal. Ketik angka 0 sampai 5.")


def main(argv):
    if not check_dependencies():
        return 1
    today_us = (datetime.now(UTC) - timedelta(hours=12)).date()
    if not argv:
        menu()
        return 0
    command = argv[0]
    if command == "hari-ini":
        return 0 if predict(today_us) else 1
    if command == "besok":
        return 0 if predict(today_us + timedelta(days=1)) else 1
    if command == "tanggal" and len(argv) == 2:
        try:
            day = date.fromisoformat(argv[1])
        except ValueError:
            print("Format tanggal salah. Contoh: python nhl.py tanggal 2026-12-20")
            return 1
        return 0 if predict(day) else 1
    if command == "update":
        return 0 if update_data() else 1
    if command == "hasil":
        return 0 if show_results() else 1
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
