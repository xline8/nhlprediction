#!/usr/bin/env python3
"""
Model NHL v2: revisi atas v1 (model_run.py).

Perubahan metode vs v1:
1. Rating serangan/pertahanan DIFIT dari skor regulasi per laga (bukan agregat
   musim mentah), dengan model Poisson log-linier gabungan:
       log lam_home = mu + eta*(bukan netral) + att[home] - def[away]
       log lam_away = mu + att[away] - def[home]
   Fit gabungan dari jaringan laga = penyesuaian kekuatan jadwal otomatis.
   - Bobot peluruhan waktu: w = 0.5 ** (umur_laga_hari / HALF_LIFE), HALF_LIFE=28
     hari (~15 laga per tim pada tempo musim ini): laga terakhir berbobot besar.
   - Shrinkage ridge: penalti KAPPA * sum(att^2 + def^2), KAPPA=15, menarik
     rating tim sampel kecil ke rata-rata liga (0).
2. Regresi keberuntungan kiper: pengali pertahanan per tim dari tembakan:
       sv_disusut = (saves + SV_LIGA * PRIOR_SHOTS) / (SA + PRIOR_SHOTS),
       PRIOR_SHOTS = 800 tembakan.
       GA_harap = laju_SA * (1 - sv_disusut);  GA_aktual = laju GA final.
       m_def[team] = clip( (GA_harap / GA_aktual) ** GAMMA, 0.85, 1.18 ),
       GAMMA = 0.5 (regresi separuh jalan).
   lam lawan dikali m_def[team]: pertahanan yang ditopang sv% tak berkelanjutan
   (GA_aktual << GA_harap) dilunakkan (m > 1), dan sebaliknya.
3. Lapisan OT/shootout, pangsa periode 1 (0,31), dan penyesuaian istirahat
   (B2B x0,95; istirahat>=3 hari x1,01) TIDAK berubah dari v1: dinyatakan
   terbuka agar perbandingan v1 vs v2 bersih.

Validasi walk-forward: untuk setiap tanggal laga 26 Okt–12 Nov 2026, kedua
versi memprediksi hanya dari data sebelum tanggal itu.

Skor regulasi diturunkan dari skor final: laga OT/SO berarti regulasi seri,
jadi gol regulasi pemenang = skor final pemenang - 1.
"""

import glob
import json
import math
import os
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

# Konstanta terdeklarasi
HALF_LIFE_DAYS = 28.0  # peluruhan waktu (~15 laga per tim)
KAPPA = 15.0  # ridge shrinkage rating ke rata-rata liga
PRIOR_SHOTS = 800.0  # prior sv% (ekuivalen tembakan)
GAMMA_SV = 0.5  # kekuatan regresi keberuntungan kiper
M_MIN, M_MAX = 0.85, 1.18  # batas pengali pertahanan sv%
OT_DECIDE = 0.73  # sama seperti v1
P1_SHARE = 0.31  # sama seperti v1
REST_B2B, REST_FRESH = 0.95, 1.01  # sama seperti v1


# Muat jadwal
def load_json(p):
    with open(p) as f:
        return json.load(f)


sched_files = [BASE + "schedules_raw.json"] + sorted(glob.glob(BASE + "schedule_2026-10-*.json"))
games_by_id = {}
for p in sched_files:
    data = load_json(p)
    weeks = [data] if "gameWeek" in data else list(data.values())
    for wk in weeks:
        for day in wk["gameWeek"]:
            for g in day["games"]:
                g["_date"] = day["date"]
                games_by_id[g["id"]] = g
GAMES = [g for g in games_by_id.values() if g["gameType"] == 2]
for g in GAMES:
    g["_dt"] = datetime.fromisoformat(g["startTimeUTC"].replace("Z", "+00:00"))
GAMES.sort(key=lambda g: g["_dt"])

TEAMS = sorted({g[s]["abbrev"] for g in GAMES for s in ("homeTeam", "awayTeam")})
TIDX = {t: i for i, t in enumerate(TEAMS)}
N_T = len(TEAMS)


def reg_goals(g):
    """(gol regulasi kandang, gol regulasi tandang, pemenang ML) untuk laga selesai."""
    hs, as_ = g["homeTeam"]["score"], g["awayTeam"]["score"]
    lpt = g.get("gameOutcome", {}).get("lastPeriodType", "REG")
    ml_h = hs > as_
    if lpt == "REG":
        return hs, as_, ml_h
    # OT/SO: regulasi seri -> kurangi gol penentu dari pemenang
    if ml_h:
        return hs - 1, as_, True
    return hs, as_ - 1, False


def local_date(g):
    off = g.get("venueUTCOffset", "+00:00")
    sign = 1 if off[0] == "+" else -1
    tz = timezone(sign * timedelta(hours=int(off[1:3]), minutes=int(off[4:6])))
    return g["_dt"].astimezone(tz).date()


team_hist = defaultdict(list)
for g in GAMES:
    team_hist[g["homeTeam"]["abbrev"]].append(g)
    team_hist[g["awayTeam"]["abbrev"]].append(g)


def rest_days(ab, this_g, upto_dt):
    prev = None
    for g in team_hist[ab]:
        if g["_dt"] < upto_dt and g["id"] != this_g["id"]:
            if prev is None or g["_dt"] > prev["_dt"]:
                prev = g
    if prev is None:
        return None
    return max((local_date(this_g) - local_date(prev)).days - 1, 0)


def rest_factor(r):
    if r == 0:
        return REST_B2B
    if r is not None and r >= 3:
        return REST_FRESH
    return 1.0


# Ringkasan tim per tanggal (untuk komponen sv% & SOG)
ASOF = load_json(BASE + "team_summary_asof.json")
ID2AB = {}
for g in GAMES:
    for s in ("homeTeam", "awayTeam"):
        ID2AB[g[s]["id"]] = g[s]["abbrev"]


def asof_summary(cutoff_date):
    """dict abbrev -> baris ringkasan kumulatif sampai cutoff_date (inklusif)."""
    key = cutoff_date.isoformat()
    if key not in ASOF:
        return None
    return {ID2AB[r["teamId"]]: r for r in ASOF[key]}


def sv_multiplier(cutoff_date):
    """pengali pertahanan per tim dari regresi sv% yang disusutkan."""
    summ = asof_summary(cutoff_date)
    tot_sa = sum(r["shotsAgainstPerGame"] * r["gamesPlayed"] for r in summ.values())
    tot_ga = sum(r["goalsAgainst"] for r in summ.values())
    lg_sv = 1.0 - tot_ga / tot_sa
    m = {}
    for ab, r in summ.items():
        gp = r["gamesPlayed"]
        sa = r["shotsAgainstPerGame"] * gp
        ga = r["goalsAgainst"]
        saves = sa - ga
        sv_shrunk = (saves + lg_sv * PRIOR_SHOTS) / (sa + PRIOR_SHOTS)
        ga_exp = (sa / gp) * (1.0 - sv_shrunk)
        ga_act = ga / gp
        m[ab] = float(min(M_MAX, max(M_MIN, (ga_exp / ga_act) ** GAMMA_SV)))
    return m, lg_sv


# Matriks probabilitas (dipakai bersama v1 & v2)
def pois(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


def markets(lam_h, lam_a, sog_exp=None):
    N = 13
    ph = [pois(i, lam_h) for i in range(N)]
    pa = [pois(i, lam_a) for i in range(N)]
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
    nrm = p_hw + p_dr + p_aw
    p_hw, p_dr, p_aw = p_hw / nrm, p_dr / nrm, p_aw / nrm
    rel_h = p_hw / (p_hw + p_aw) if (p_hw + p_aw) > 0 else 0.5
    p_ml_h = p_hw + p_dr * (OT_DECIDE * rel_h + (1 - OT_DECIDE) * 0.5)
    p_ml_a = p_aw + p_dr * (OT_DECIDE * (1 - rel_h) + (1 - OT_DECIDE) * 0.5)

    def over(dist, line):
        return sum(p for t, p in dist.items() if t > line)

    def team_over(lam, line):
        return sum(pois(k, lam) for k in range(25) if k > line)

    out = {
        "lam_h": lam_h,
        "lam_a": lam_a,
        "p_reg_h": p_hw,
        "p_draw": p_dr,
        "p_reg_a": p_aw,
        "p_ml_h": p_ml_h,
        "p_ml_a": p_ml_a,
        "o55": over(dist_total, 5.5),
        "o65": over(dist_total, 6.5),
        "btts": (1 - math.exp(-lam_h)) * (1 - math.exp(-lam_a)),
        "p1_o15": over({k: pois(k, (lam_h + lam_a) * P1_SHARE) for k in range(10)}, 1.5),
        "tt_h_o25": team_over(lam_h, 2.5),
        "tt_h_o35": team_over(lam_h, 3.5),
        "tt_a_o25": team_over(lam_a, 2.5),
        "tt_a_o35": team_over(lam_a, 3.5),
    }
    if sog_exp is not None:
        dist_sog = {k: pois(k, sog_exp) for k in range(120)}
        out["sog_exp"] = sog_exp
        out["sog_o545"] = over(dist_sog, 54.5)
        out["sog_o565"] = over(dist_sog, 56.5)
    return out


# V1: agregat musim (direplikasi persis dari model_run.py)
def v1_predict(g, train):
    """train = laga selesai sebelum tanggal g. Agregat skor final seperti v1 asli."""
    gf = defaultdict(float)
    ga = defaultdict(float)
    gp = defaultdict(int)
    hgf = hgp = rgf = rgp = 0.0
    for t in train:
        h = t["homeTeam"]["abbrev"]
        a = t["awayTeam"]["abbrev"]
        hs, as_ = t["homeTeam"]["score"], t["awayTeam"]["score"]
        gf[h] += hs
        ga[h] += as_
        gp[h] += 1
        gf[a] += as_
        ga[a] += hs
        gp[a] += 1
        hgf += hs
        hgp += 1
        rgf += as_
        rgp += 1
    rates = {t: gf[t] / gp[t] for t in gp}
    lg = sum(rates.values()) / len(rates)
    home_f = (hgf / hgp) / lg
    road_f = (rgf / rgp) / lg
    h = g["homeTeam"]["abbrev"]
    a = g["awayTeam"]["abbrev"]
    lam_h = (
        lg * (gf[h] / gp[h] / lg) * (ga[a] / gp[a] / lg) * (1.0 if g.get("neutralSite") else home_f)
    )
    lam_a = (
        lg * (gf[a] / gp[a] / lg) * (ga[h] / gp[h] / lg) * (1.0 if g.get("neutralSite") else road_f)
    )
    if g.get("neutralSite"):
        lam_h = lg * (gf[h] / gp[h] / lg) * (ga[a] / gp[a] / lg)
        lam_a = lg * (gf[a] / gp[a] / lg) * (ga[h] / gp[h] / lg)
    rh = rest_days(h, g, g["_dt"])
    ra = rest_days(a, g, g["_dt"])
    lam_h *= rest_factor(rh)
    lam_a *= rest_factor(ra)
    return markets(lam_h, lam_a)


# V2: fit Poisson gabungan berbobot + ridge
def fit_v2(train, ref_dt):
    """Kembalikan (mu, eta, att, def) dari laga selesai `train`, bobot peluruhan ke ref_dt."""
    rows = []
    for g in train:
        rh_, ra_, _ = reg_goals(g)
        w = 0.5 ** ((ref_dt - g["_dt"]).total_seconds() / 86400.0 / HALF_LIFE_DAYS)
        rows.append(
            (
                TIDX[g["homeTeam"]["abbrev"]],
                TIDX[g["awayTeam"]["abbrev"]],
                rh_,
                ra_,
                w,
                0.0 if g.get("neutralSite") else 1.0,
            )
        )
    H = np.array([r[0] for r in rows])
    A = np.array([r[1] for r in rows])
    YH = np.array([r[2] for r in rows], float)
    YA = np.array([r[3] for r in rows], float)
    W = np.array([r[4] for r in rows])
    NEU = np.array([r[5] for r in rows])

    def nll_grad(theta):
        mu, eta = theta[0], theta[1]
        att, dfn = theta[2 : 2 + N_T], theta[2 + N_T : 2 + 2 * N_T]
        lh = mu + eta * NEU + att[H] - dfn[A]
        la = mu + att[A] - dfn[H]
        lamh, lama = np.exp(lh), np.exp(la)
        nll = -np.sum(W * (YH * lh - lamh + YA * la - lama)) + KAPPA * (
            np.sum(att**2) + np.sum(dfn**2)
        )
        # gradien negatif log-likelihood (untuk minimisasi: d nll/d theta)
        ch = W * (lamh - YH)
        ca = W * (lama - YA)
        grad = np.zeros_like(theta)
        grad[0] = np.sum(ch) + np.sum(ca)
        grad[1] = np.sum(ch * NEU)
        np.add.at(grad, 2 + H, ch)
        np.add.at(grad, 2 + A, ca)  # att
        np.add.at(grad, 2 + N_T + A, -ch)
        np.add.at(grad, 2 + N_T + H, -ca)  # def
        grad[2 : 2 + N_T] += 2 * KAPPA * att
        grad[2 + N_T :] += 2 * KAPPA * dfn
        return nll, grad

    theta0 = np.zeros(2 + 2 * N_T)
    theta0[0] = math.log(3.1)
    sol = minimize(
        lambda th: nll_grad(th),
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    th = sol.x
    mu, eta = th[0], th[1]
    att = th[2 : 2 + N_T].copy()
    dfn = th[2 + N_T :].copy()
    # pusatkan rating (kosmetik identifikasi; mu menyerap rata-rata)
    mu += att.mean() - dfn.mean()
    att -= att.mean()
    dfn -= dfn.mean()
    return mu, eta, att, dfn, sol.success


def v2_predict(g, fit, m_def):
    mu, eta, att, dfn, _ = fit
    h = g["homeTeam"]["abbrev"]
    a = g["awayTeam"]["abbrev"]
    lam_h = math.exp(mu + (0.0 if g.get("neutralSite") else eta) + att[TIDX[h]] - dfn[TIDX[a]])
    lam_a = math.exp(mu + att[TIDX[a]] - dfn[TIDX[h]])
    # regresi keberuntungan kiper: lam tim dikali pengali pertahanan LAWAN
    lam_h *= m_def[a]
    lam_a *= m_def[h]
    rh = rest_days(h, g, g["_dt"])
    ra = rest_days(a, g, g["_dt"])
    lam_h *= rest_factor(rh)
    lam_a *= rest_factor(ra)
    return markets(lam_h, lam_a)


def sog_expectation(g, summ):
    h = g["homeTeam"]["abbrev"]
    a = g["awayTeam"]["abbrev"]
    return (summ[h]["shotsForPerGame"] + summ[a]["shotsAgainstPerGame"]) / 2 + (
        summ[a]["shotsForPerGame"] + summ[h]["shotsAgainstPerGame"]
    ) / 2


# Validasi walk-forward
done = [g for g in GAMES if g["gameState"] in ("OFF", "FINAL")]
val_dates = sorted({g["_date"] for g in done if "2026-10-26" <= g["_date"] <= "2026-11-12"})
print("Tanggal validasi:", val_dates[0], "s/d", val_dates[-1], f"({len(val_dates)} hari)")


def metrics(recs):
    """recs: list of (p_ml_h, (p_reg_h,p_draw,p_reg_a), ml_home_actual, reg_outcome 0/1/2)."""
    ll_ml = br_ml = ll_rg = br_rg = pw = 0.0
    wrong70 = 0
    for p_ml_h, pr, ml_h, reg in recs:
        eps = 1e-12
        p_win = p_ml_h if ml_h else 1 - p_ml_h
        ll_ml += -math.log(max(p_win, eps))
        br_ml += (p_ml_h - (1.0 if ml_h else 0.0)) ** 2
        pw += p_win
        ll_rg += -math.log(max(pr[reg], eps))
        br_rg += sum((pr[k] - (1.0 if k == reg else 0.0)) ** 2 for k in range(3))
        if max(p_ml_h, 1 - p_ml_h) >= 0.70 and ((p_ml_h >= 0.5) != ml_h):
            wrong70 += 1
    n = len(recs)
    return {
        "n": n,
        "logloss_ml": ll_ml / n,
        "brier_ml": br_ml / n,
        "logloss_reg": ll_rg / n,
        "brier_reg": br_rg / n,
        "mean_p_winner": pw / n,
        "wrong70": wrong70,
    }


recs = {"v1": [], "v2": []}
per_game_val = []
for d in val_dates:
    train = [g for g in done if g["_date"] < d]
    todays = [g for g in done if g["_date"] == d]
    ref_dt = min(g["_dt"] for g in todays)
    cutoff = date.fromisoformat(d) - timedelta(days=1)
    fit = fit_v2(train, ref_dt)
    m_def, lg_sv = sv_multiplier(cutoff)
    for g in todays:
        rg_h, rg_a, ml_h = reg_goals(g)
        reg = 0 if rg_h > rg_a else (1 if rg_h == rg_a else 2)
        for ver, pred in (
            ("v1", v1_predict(g, train)),
            ("v2", v2_predict(g, fit, m_def)),
        ):
            recs[ver].append(
                (
                    pred["p_ml_h"],
                    (pred["p_reg_h"], pred["p_draw"], pred["p_reg_a"]),
                    ml_h,
                    reg,
                )
            )
        per_game_val.append(
            {
                "id": g["id"],
                "date": d,
                "away": g["awayTeam"]["abbrev"],
                "home": g["homeTeam"]["abbrev"],
                "ml_home": ml_h,
                "reg": reg,
                "p_ml_h_v1": v1_predict(g, train)["p_ml_h"],
                "p_ml_h_v2": v2_predict(g, fit, m_def)["p_ml_h"],
            }
        )
    print(f"{d}: {len(todays)} laga, train {len(train)}", flush=True)

M = {v: metrics(r) for v, r in recs.items()}
print(json.dumps(M, indent=1))

# Penerapan: Sabtu 19 Des 2026 WIB (8 laga, tanggal US 2026-12-18)
TARGETS = [
    ("CHI", "OTT"),
    ("NSH", "NYR"),
    ("DET", "PHI"),
    ("SEA", "PIT"),
    ("MTL", "BUF"),
    ("ANA", "MIN"),
    ("CAR", "COL"),
    ("NYI", "VGK"),
]
train_now = [g for g in done if g["_date"] <= "2026-12-17"]
ref_now = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
fit_now = fit_v2(train_now, ref_now)
# Snapshot 2026-12-17 tidak bisa ditarik (API stats 400); pakai 2026-12-15.
m_now, lg_sv_now = sv_multiplier(date(2026, 12, 15))
summ_now = asof_summary(date(2026, 12, 15))
v1_out = load_json(BASE + "model_out.json")
V1 = {r["id"]: r for r in v1_out["games"]}

today = []
for aw, hm in TARGETS:
    g = next(
        g
        for g in GAMES
        if g["_date"] == "2026-12-18"
        and g["awayTeam"]["abbrev"] == aw
        and g["homeTeam"]["abbrev"] == hm
    )
    p2 = v2_predict(g, fit_now, m_now)
    p2 = dict(p2)
    p2.update(markets(p2["lam_h"], p2["lam_a"], sog_expectation(g, summ_now)))
    p1 = V1[g["id"]]
    today.append(
        {
            "id": g["id"],
            "utc": g["startTimeUTC"],
            "away": aw,
            "home": hm,
            "v1": {
                k: p1[k]
                for k in (
                    "xg_h",
                    "xg_a",
                    "p_ml_h",
                    "p_ml_a",
                    "o55",
                    "o65",
                    "btts",
                    "p1_o15",
                    "tt_h_o25",
                    "tt_h_o35",
                    "tt_a_o25",
                    "tt_a_o35",
                    "sog_o545",
                    "sog_o565",
                )
            },
            "v2": p2,
            "m_def_home": m_now[hm],
            "m_def_away": m_now[aw],
            "att": {hm: float(fit_now[2][TIDX[hm]]), aw: float(fit_now[2][TIDX[aw]])},
            "def": {hm: float(fit_now[3][TIDX[hm]]), aw: float(fit_now[3][TIDX[aw]])},
        }
    )
    print(
        aw,
        "@",
        hm,
        f"v1 ML home {p1['p_ml_h']:.3f} -> v2 {p2['p_ml_h']:.3f}",
        f"xG v2 {p2['lam_a']:.2f}-{p2['lam_h']:.2f}",
        flush=True,
    )

json.dump(
    {
        "constants": {
            "half_life_days": HALF_LIFE_DAYS,
            "kappa": KAPPA,
            "prior_shots": PRIOR_SHOTS,
            "gamma_sv": GAMMA_SV,
            "ot_decide": OT_DECIDE,
            "p1_share": P1_SHARE,
        },
        "validation": M,
        "validation_games": per_game_val,
        "today": today,
        "lg_sv_now": lg_sv_now,
        "ratings_now": {
            t: {
                "att": float(fit_now[2][TIDX[t]]),
                "def": float(fit_now[3][TIDX[t]]),
                "m_def": m_now[t],
            }
            for t in TEAMS
        },
    },
    open(BASE + "model_v2_out.json", "w"),
    indent=1,
)
print("saved model_v2_out.json")
