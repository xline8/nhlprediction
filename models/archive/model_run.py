#!/usr/bin/env python3
"""
Model awal NHL: satu malam.
Rating serangan/pertahanan dari statistik musim (NHL API resmi), matriks
Poisson untuk gol regulasi, lapisan OT/shootout, faktor istirahat eksplisit.
Bukan sistem teruji: belum lolos gerbang jendela tersegel.
"""

import json
import math
import os
from collections import defaultdict
from datetime import UTC, datetime, timedelta, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


# Muat data
def load(name):
    with open(BASE + name) as f:
        return json.load(f)


schedules = load("schedules_raw.json")
standings = load("standings_raw.json")["standings"]
tsum = {r["teamId"]: r for r in load("team_summary_raw.json")["data"]}
clubstats = load("club_stats_raw.json")

TEAM_ID = {}  # abbrev -> id
ID_TEAM = {}
for r in standings:
    ab = r["teamAbbrev"]["default"]
    TEAM_ID[ab] = None
# id tim dari team summary via nama penuh tidak langsung; petakan lewat jadwal
games_all = {}
for wk in schedules.values():
    for day in wk["gameWeek"]:
        for g in day["games"]:
            games_all[g["id"]] = g
for g in games_all.values():
    for side in ("homeTeam", "awayTeam"):
        ID_TEAM[g[side]["id"]] = g[side]["abbrev"]
        TEAM_ID[g[side]["abbrev"]] = g[side]["id"]

# ringkasan tim per abbrev
SUM = {}
for tid, r in tsum.items():
    SUM[ID_TEAM[tid]] = r

# statistik klasemen per abbrev (GF/GA, split kandang/tandang, L10)
STD = {r["teamAbbrev"]["default"]: r for r in standings}

# rata-rata liga
teams = sorted(SUM)
lg_gf = sum(SUM[t]["goalsForPerGame"] for t in teams) / len(teams)
lg_sf = sum(SUM[t]["shotsForPerGame"] for t in teams) / len(teams)

# faktor kandang dari split klasemen musim ini
h_gp = sum(STD[t]["homeGamesPlayed"] for t in teams)
r_gp = sum(STD[t]["roadGamesPlayed"] for t in teams)
home_gf_pg = sum(STD[t]["homeGoalsFor"] for t in teams) / h_gp
road_gf_pg = sum(STD[t]["roadGoalsFor"] for t in teams) / r_gp
HOME_SCORING = home_gf_pg / lg_gf  # pengali mencetak gol di kandang
ROAD_SCORING = road_gf_pg / lg_gf  # pengali mencetak gol di tandang

# kiper utama tiap tim (start terbanyak) + sv% tim
GOALIE = {}
for ab, cs in clubstats.items():
    gs = [g for g in cs.get("goalies", []) if g.get("gamesStarted", 0) > 0]
    if not gs:
        GOALIE[ab] = None
        continue
    gs.sort(key=lambda g: -g["gamesStarted"])
    tot_sa = sum(g["shotsAgainst"] for g in gs)
    tot_sv = sum(g["saves"] for g in gs)
    GOALIE[ab] = {
        "name": gs[0]["firstName"]["default"] + " " + gs[0]["lastName"]["default"],
        "gs": gs[0]["gamesStarted"],
        "sv": gs[0].get("savePercentage"),
        "team_sv": (tot_sv / tot_sa) if tot_sa else None,
    }


# Riwayat laga untuk istirahat & bentuk
def local_date(g):
    off = g.get("venueUTCOffset", "+00:00")
    sign = 1 if off[0] == "+" else -1
    hh, mm = int(off[1:3]), int(off[4:6])
    tz = timezone(sign * timedelta(hours=hh, minutes=mm))
    t = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
    return t.astimezone(tz).date()


team_games = defaultdict(list)  # abbrev -> list of (utc_dt, game)
for g in games_all.values():
    if g["gameType"] != 2:
        continue
    t = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
    team_games[g["homeTeam"]["abbrev"]].append((t, g))
    team_games[g["awayTeam"]["abbrev"]].append((t, g))
for ab in team_games:
    team_games[ab].sort(key=lambda x: x[0])


def rest_info(ab, this_game):
    """hari istirahat penuh (tanggal lokal) sebelum laga ini; B2B bila 0."""
    t_this = datetime.fromisoformat(this_game["startTimeUTC"].replace("Z", "+00:00"))
    prev = None
    for t, g in team_games[ab]:
        if g["id"] == this_game["id"]:
            break
        if t < t_this:
            prev = g
    if prev is None:
        return None, None
    d = (local_date(this_game) - local_date(prev)).days - 1
    return max(d, 0), prev


# Model
P1_SHARE = 0.31  # pangsa gol periode 1 (asumsi dinyatakan eksplisit)
OT_DECIDE = 0.73  # pangsa seri yang selesai di OT 3v3, sisanya shootout
REST_B2B = 0.95  # pengali xG tim back-to-back
REST_FRESH = 1.01  # pengali xG tim istirahat >=3 hari


def pois(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


def analyse(g):
    h = g["homeTeam"]["abbrev"]
    a = g["awayTeam"]["abbrev"]
    atk_h = SUM[h]["goalsForPerGame"] / lg_gf
    def_h = SUM[h]["goalsAgainstPerGame"] / lg_gf
    atk_a = SUM[a]["goalsForPerGame"] / lg_gf
    def_a = SUM[a]["goalsAgainstPerGame"] / lg_gf
    hf_h, hf_a = HOME_SCORING, ROAD_SCORING
    if g.get("neutralSite"):
        hf_h = hf_a = 1.0  # situs netral: tanpa faktor kandang
    xg_h = lg_gf * atk_h * def_a * hf_h
    xg_a = lg_gf * atk_a * def_h * hf_a
    rh, _ = rest_info(h, g)
    ra, _ = rest_info(a, g)
    adj = []
    for side, r in (("H", rh), ("A", ra)):
        f = 1.0
        if r == 0:
            f = REST_B2B
            adj.append((side, "B2B x0.95"))
        elif r is not None and r >= 3:
            f = REST_FRESH
            adj.append((side, "istirahat>=3 x1.01"))
        if side == "H":
            xg_h *= f
        else:
            xg_a *= f
    # matriks Poisson regulasi
    N = 13
    ph = [pois(i, xg_h) for i in range(N)]
    pa = [pois(i, xg_a) for i in range(N)]
    p_hw = p_dr = p_aw = 0.0
    dist_total = defaultdict(float)
    for i in range(N):
        for j in range(N):
            p = ph[i] * pa[j]
            if i > j:
                p_hw += p
            elif i == j:
                p_dr += p
            else:
                p_aw += p
            dist_total[i + j] += p
    _norm = p_hw + p_dr + p_aw
    p_hw, p_dr, p_aw = p_hw / _norm, p_dr / _norm, p_aw / _norm
    # moneyline incl OT/SO
    rel_h = p_hw / (p_hw + p_aw) if (p_hw + p_aw) > 0 else 0.5
    p_ml_h = p_hw + p_dr * (OT_DECIDE * rel_h + (1 - OT_DECIDE) * 0.5)
    p_ml_a = p_aw + p_dr * (OT_DECIDE * (1 - rel_h) + (1 - OT_DECIDE) * 0.5)

    def over(dist, line):
        return sum(p for t, p in dist.items() if t > line)

    tot = xg_h + xg_a
    # BTTS regulasi (shootout tidak dihitung gol tim)
    p_btts = (1 - math.exp(-xg_h)) * (1 - math.exp(-xg_a))
    # periode 1
    lam1 = tot * P1_SHARE
    dist1 = {k: pois(k, lam1) for k in range(10)}

    # team totals
    def team_over(lam, line):
        return sum(pois(k, lam) for k in range(20) if k > line)

    # SOG gabungan
    sog_exp = (SUM[h]["shotsForPerGame"] + SUM[a]["shotsAgainstPerGame"]) / 2 + (
        SUM[a]["shotsForPerGame"] + SUM[h]["shotsAgainstPerGame"]
    ) / 2
    dist_sog = {k: pois(k, sog_exp) for k in range(120)}
    res = {
        "id": g["id"],
        "utc": g["startTimeUTC"],
        "home": h,
        "away": a,
        "home_name": g["homeTeam"].get("placeName", {}).get("default", h),
        "away_name": g["awayTeam"].get("placeName", {}).get("default", a),
        "venue": g.get("venue", {}).get("default"),
        "neutral": g.get("neutralSite", False),
        "state": g["gameState"],
        "xg_h": xg_h,
        "xg_a": xg_a,
        "rest_h": rh,
        "rest_a": ra,
        "rest_adj": adj,
        "p_reg_h": p_hw,
        "p_draw": p_dr,
        "p_reg_a": p_aw,
        "p_ml_h": p_ml_h,
        "p_ml_a": p_ml_a,
        "o55": over(dist_total, 5.5),
        "o65": over(dist_total, 6.5),
        "p1_o15": over(dist1, 1.5),
        "btts": p_btts,
        "tt_h_o25": team_over(xg_h, 2.5),
        "tt_h_o35": team_over(xg_h, 3.5),
        "tt_a_o25": team_over(xg_a, 2.5),
        "tt_a_o35": team_over(xg_a, 3.5),
        "sog_exp": sog_exp,
        "sog_o545": over(dist_sog, 54.5),
        "sog_o565": over(dist_sog, 56.5),
        "sog_o585": over(dist_sog, 58.5),
        "sog_o605": over(dist_sog, 60.5),
        "sog_o625": over(dist_sog, 62.5),
        "score": (g["homeTeam"].get("score"), g["awayTeam"].get("score")),
    }
    return res


# Jendela target
lo = datetime(2026, 12, 18, 17, 0, tzinfo=UTC)
hi = datetime(2026, 12, 19, 17, 0, tzinfo=UTC)
targets = []
for g in games_all.values():
    if g["gameType"] != 2:
        continue
    t = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
    if lo <= t < hi:
        targets.append(g)
targets.sort(key=lambda g: g["startTimeUTC"])

results = [analyse(g) for g in targets]
print(
    f"Liga: GF/laga {lg_gf:.3f} | SOG/laga/tim {lg_sf:.1f} | "
    f"faktor kandang {HOME_SCORING:.3f} / tandang {ROAD_SCORING:.3f}"
)
print(f"Laga dianalisis: {len(results)}")
json.dump(
    {
        "lg_gf": lg_gf,
        "lg_sf": lg_sf,
        "home_scoring": HOME_SCORING,
        "road_scoring": ROAD_SCORING,
        "games": results,
        "goalie": GOALIE,
        "sum": {
            t: {
                k: SUM[t][k]
                for k in (
                    "goalsForPerGame",
                    "goalsAgainstPerGame",
                    "shotsForPerGame",
                    "shotsAgainstPerGame",
                    "powerPlayPct",
                    "penaltyKillPct",
                )
            }
            for t in teams
        },
        "std": {
            t: {
                k: STD[t][k]
                for k in (
                    "gamesPlayed",
                    "wins",
                    "losses",
                    "otLosses",
                    "goalFor",
                    "goalAgainst",
                    "l10Wins",
                    "l10Losses",
                    "l10OtLosses",
                    "l10GoalsFor",
                    "l10GoalsAgainst",
                    "homeGamesPlayed",
                    "homeWins",
                    "roadWins",
                )
            }
            for t in teams
        },
    },
    open(BASE + "model_out.json", "w"),
    indent=1,
)
for r in results:
    print(
        r["utc"],
        r["away"],
        "@",
        r["home"],
        f"xG {r['xg_a']:.2f}-{r['xg_h']:.2f}",
        f"ML {r['p_ml_a']:.2f}/{r['p_ml_h']:.2f}",
        f"O5.5 {r['o55']:.2f} O6.5 {r['o65']:.2f}",
        f"rest A/H: {r['rest_a']}/{r['rest_h']}",
        r["state"],
    )
