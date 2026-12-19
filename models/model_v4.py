#!/usr/bin/env python3
"""NHL model v4, production pricer.

Poisson ratings with rest covariates and a save-percentage multiplier,
Dixon-Coles correction, empirical OT/SO layer, Elo blend, trailing
shots-on-goal layer, rolling calibration, and a goalie adjustment for
today's games. Constants selected on the 2023/24-2024/25 development
window are frozen below; models/research_v4.py re-derives and audits
them (grids, metrics, adoption verdicts live there, not here).

Rolling quantities are not frozen: calibration, the OT layer, Elo
ratings and the final fit update as games accumulate. The walk-forward
streams below exist to feed that rolling calibration honestly: every
historical prediction uses only games before its date.

Usage:
  python models/model_v4.py --date 2026-12-18 --fixtures fixtures.json

Fixtures JSON: a list of {"away", "home", "utc", "id"} objects, or an
object with a "today" list in that shape. Without --fixtures, fixtures.json
in the repo root is used. --date is the US game date; it defaults to the
earliest fixture time minus 12 hours, which maps evening US games that
start after midnight UTC back to their US date.
"""

import argparse
import bisect
import csv
import json
import math
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (  # noqa: E402
    P1_SHARE,
    apply_temperature,
    blend_p,
    markets,
    platt_apply,
    recommend,
    sog_adjust,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ap = argparse.ArgumentParser(description="NHL model v4 production pricer")
_ap.add_argument("--date", help="US game date YYYY-MM-DD (default: from fixtures)")
_ap.add_argument("--fixtures", help="fixtures JSON path (default: <repo>/fixtures.json)")
_ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
_ap.add_argument("--club-stats", default=os.path.join(ROOT, "club_stats_raw.json"))
_ap.add_argument("--output", default=os.path.join(ROOT, "model_v4_out.json"))
ARGS = _ap.parse_args()
DATA = ARGS.data_dir


def load_fixtures():
    path = ARGS.fixtures or os.path.join(ROOT, "fixtures.json")
    if not os.path.exists(path):
        sys.exit(f"fixtures file not found: {path} (pass --fixtures)")
    raw = json.load(open(path))
    rows = raw["today"] if isinstance(raw, dict) else raw
    out = []
    for r in rows:
        for key in ("away", "home", "utc", "id"):
            if key not in r:
                sys.exit(f"fixture missing {key!r} in {path}: {r}")
        out.append((r["away"], r["home"], r["utc"], r["id"]))
    if not out:
        sys.exit(f"no fixtures in {path}")
    return out


TARGETS = load_fixtures()
if ARGS.date:
    REF_DATE = date.fromisoformat(ARGS.date)
else:
    _first = min(datetime.fromisoformat(t[2].replace("Z", "+00:00")) for t in TARGETS)
    REF_DATE = (_first - timedelta(hours=12)).date()
REF_ORD = REF_DATE.toordinal()
for _aw, _hm, _utc, _gid in TARGETS:
    _d = datetime.fromisoformat(_utc.replace("Z", "+00:00")).date()
    if _d not in (REF_DATE, REF_DATE + timedelta(days=1)):
        sys.exit(f"fixture {_aw}@{_hm} utc {_utc} does not match --date {REF_DATE}")

# Konstanta a priori (bukan hasil intip jendela uji)
GAMMA_SV = 0.5  # regresi keberuntungan kiper (dari v2)
M_MIN, M_MAX = 0.85, 1.18  # batas pengali sv% (dari v2)
GAMMA_RIDGE = 25.0  # ridge ringan untuk koefisien istirahat
CAL_MIN_HIST = 200
TEMP_GRID = np.round(np.arange(0.50, 2.501, 0.02), 2)
PLATT_PRIOR = 10.0
ELO_KEEP = 0.7  # retensi rating antar-musim (praktik 538)

# Konstanta terpilih di jendela pengembangan 2023/24-2024/25, dibekukan
# 2026-12-19. Audit/derivasi ulang: models/research_v4.py.
HL_STAR = 56.0  # half-life decay rating (hari)
KAPPA_STAR = 15.0  # ridge rating
PRIOR_STAR = 1600.0  # prior sv% snapshot
RHO = -0.15  # Dixon-Coles
ELO_K, ELO_H = 8.0, 40.0
W_STAR = 0.55  # bobot model pada blend Elo
SOG_BETA = [0.05175913061959069, 0.950713357696448, 0.017778017908357754, -0.047242351991262664]
SOG_LAYER = {
    "n_fit": 2534,
    "b0": SOG_BETA[0],
    "a_logit": SOG_BETA[1],
    "b_for": SOG_BETA[2],
    "b_ag": SOG_BETA[3],
    "se": [0.0486439857338222, 0.14603304014857038, 0.011708789277652636, 0.012290832864224834],
    "z_for": 1.5183480961852163,
    "z_ag": -3.8437063226831354,
}
GOALIE_CAP = 0.04  # batas penyesuaian kiper (poin probabilitas)
B2B_BACKUP_BASE = 0.63  # jangkar literatur (Edgehalla, via ilmu doc)
RESTED_BACKUP_BASE = 0.37
SO_PRIOR_STRENGTH = 200.0  # KOREKSI v3.1 K2: prior Beta(100,100) utk P(kandang menang SO)

# Muat data
rows = list(csv.DictReader(open(os.path.join(DATA, "games_all.csv"))))
for r in rows:
    r["dt"] = datetime.fromisoformat(r["date_utc"].replace("Z", "+00:00"))
    r["d"] = r["dt"].date()
    r["ord"] = r["d"].toordinal()
    r["gh"] = int(r["reg_home_goals"])
    r["ga"] = int(r["reg_away_goals"])
    r["ml_h"] = r["winner"] == "HOME"
    r["reg"] = 0 if r["gh"] > r["ga"] else (1 if r["gh"] == r["ga"] else 2)
rows.sort(key=lambda r: (r["ord"], r["dt"]))
GAMES = rows
TEAMS = sorted({r["home_abbrev"] for r in GAMES} | {r["away_abbrev"] for r in GAMES})
TIDX = {t: i for i, t in enumerate(TEAMS)}
N_T = len(TEAMS)
N = len(GAMES)
print(f"{N} laga, {N_T} tim", flush=True)

# istirahat per tim per laga (tanggal UTC; selisih tanggal - 1)
last_date = {}
for g in GAMES:
    for side in ("home_abbrev", "away_abbrev"):
        t = g[side]
        prev = last_date.get(t)
        g["rest_" + side] = None if prev is None else max((g["ord"] - prev) - 1, 0)
        last_date[t] = g["ord"]


def b2b(rest):
    return 1.0 if rest == 0 else 0.0


def rdc(rest):
    return 2.0 if rest is None else float(min(rest, 3))


H = np.array([TIDX[g["home_abbrev"]] for g in GAMES])
A = np.array([TIDX[g["away_abbrev"]] for g in GAMES])
YH = np.array([g["gh"] for g in GAMES], float)
YA = np.array([g["ga"] for g in GAMES], float)
NEU = np.array([0.0 if g["neutral_site"] == "1" else 1.0 for g in GAMES])
B2H = np.array([b2b(g["rest_home_abbrev"]) for g in GAMES])
B2A = np.array([b2b(g["rest_away_abbrev"]) for g in GAMES])
RDD = np.array([(rdc(g["rest_home_abbrev"]) - rdc(g["rest_away_abbrev"])) / 3.0 for g in GAMES])
ORD = np.array([g["ord"] for g in GAMES])
DATES = sorted(set(ORD.tolist()))
DATE_GAMES = defaultdict(list)
for i, g in enumerate(GAMES):
    DATE_GAMES[g["ord"]].append(i)

# Fitur SOG trailing (S1, v4)
# Semantik persis trailing_feature siklus 2/9: per (tim, musim) simpan
# riwayat nilai; trailing = rata-rata `window` laga terakhir musim ini
# bila >= min_n laga, selain itu fallback rata-rata akhir musim
# sebelumnya; tak tersedia -> None (lapisan memakai 0).
SOG_BY_GID = {}
for r in csv.DictReader(open(os.path.join(DATA, "team_sog_all.csv"))):
    SOG_BY_GID[int(r["game_id"])] = (int(r["home_sog"]), int(r["away_sog"]))
SOG_WINDOW = 10
SOG_MIN_N = 5


def trailing_sog_features():
    """Kembalikan (fd_for, fd_ag, trail_state) per indeks laga.

    fd_* = selisih rata-rata trailing kandang - tandang (atau None).
    trail_state: fungsi (tim, musim-berjalan) -> (for, ag) untuk laga
    mendatang, memakai keadaan sesudah semua laga di GAMES."""
    hist_f = defaultdict(list)  # (team, season) -> [sog_for, ...]
    hist_a = defaultdict(list)  # (team, season) -> [sog_against, ...]
    prev_f = {}  # team -> rata-rata akhir musim sebelumnya
    prev_a = {}
    fd_for = [None] * N
    fd_ag = [None] * N
    cur_season = None

    def trail(hist, prev, team, season):
        vals = hist.get((team, season), [])
        if len(vals) >= SOG_MIN_N:
            w = vals[-SOG_WINDOW:]
            return sum(w) / len(w)
        return prev.get(team)

    for i, g in enumerate(GAMES):
        season = g["season"]
        if season != cur_season:
            for (t, s), vals in list(hist_f.items()):
                if s == cur_season and vals:
                    prev_f[t] = sum(vals) / len(vals)
            for (t, s), vals in list(hist_a.items()):
                if s == cur_season and vals:
                    prev_a[t] = sum(vals) / len(vals)
            cur_season = season
        h, a = g["home_abbrev"], g["away_abbrev"]
        tf_h = trail(hist_f, prev_f, h, season)
        tf_a = trail(hist_f, prev_f, a, season)
        ta_h = trail(hist_a, prev_a, h, season)
        ta_a = trail(hist_a, prev_a, a, season)
        if tf_h is not None and tf_a is not None:
            fd_for[i] = tf_h - tf_a
        if ta_h is not None and ta_a is not None:
            fd_ag[i] = ta_h - ta_a
        hs, as_ = SOG_BY_GID[int(g["game_id"])]
        hist_f[(h, season)].append(hs)
        hist_a[(h, season)].append(as_)
        hist_f[(a, season)].append(as_)
        hist_a[(a, season)].append(hs)

    def state(team, season):
        return (
            trail(hist_f, prev_f, team, season),
            trail(hist_a, prev_a, team, season),
        )

    return fd_for, fd_ag, state


FD_FOR, FD_AG, SOG_STATE = trailing_sog_features()
print(
    f"Fitur SOG: for tersedia {sum(v is not None for v in FD_FOR)}/{N}, "
    f"against {sum(v is not None for v in FD_AG)}/{N}",
    flush=True,
)

# Snapshot sv%
SNAP = json.load(open(os.path.join(DATA, "team_summary_asof_all.json")))
SNAP_DATES = sorted(date.fromisoformat(k).toordinal() for k in SNAP)
SNAP_BY_ORD = {date.fromisoformat(k).toordinal(): v for k, v in SNAP.items()}


def snapshot_for(ord_d):
    """Snapshot terbaru dengan cutoff <= tanggal laga - 2 (anti-bocor)."""
    j = bisect.bisect_right(SNAP_DATES, ord_d - 2) - 1
    return SNAP_BY_ORD[SNAP_DATES[j]] if j >= 0 else None


def mdef_from_rows(snap, prior):
    """dict abbrev -> pengali pertahanan; juga sv liga."""
    if not snap:
        return {t: 1.0 for t in TEAMS}, 0.886
    tot_sa = sum(r["shotsAgainstPerGame"] * r["gamesPlayed"] for r in snap.values())
    tot_ga = sum(r["goalsAgainst"] for r in snap.values())
    if tot_sa <= 0:
        return {t: 1.0 for t in TEAMS}, 0.886
    lg_sv = 1.0 - tot_ga / tot_sa
    m = {}
    for t in TEAMS:
        r = snap.get(t)
        if not r or r["gamesPlayed"] <= 0:
            m[t] = 1.0
            continue
        gp = r["gamesPlayed"]
        sa = r["shotsAgainstPerGame"] * gp
        saves = sa - r["goalsAgainst"]
        sv_shr = (saves + lg_sv * prior) / (sa + prior)
        ga_exp = (sa / gp) * (1.0 - sv_shr)
        ga_act = max(r["goalsAgainst"] / gp, 0.25)  # lantai anti-bagi-nol awal musim
        m[t] = float(min(M_MAX, max(M_MIN, (ga_exp / ga_act) ** GAMMA_SV)))
    return m, lg_sv


# m_def per laga per prior (dihitung sekali; snapshot per tanggal laga)
GAME_SNAP = [snapshot_for(g["ord"]) for g in GAMES]
_mh = np.ones(N)
_ma = np.ones(N)
_cache = {}
for i, g in enumerate(GAMES):
    if g["ord"] not in _cache:
        _cache[g["ord"]] = mdef_from_rows(GAME_SNAP[i], PRIOR_STAR)[0]
    _m = _cache[g["ord"]]
    _mh[i] = _m[g["home_abbrev"]]
    _ma[i] = _m[g["away_abbrev"]]
MDEF = (_mh, _ma)


# Fit rating
def fit_model(kind, k_end, ref_ord, hl, kappa, warm):
    """Fit dari laga [0, k_end). kind: 'plain' (v2) atau 'v3' (+kovariat istirahat)."""
    sl = slice(0, k_end)
    w = 0.5 ** ((ref_ord - ORD[sl]) / hl)
    h, a = H[sl], A[sl]
    yh, ya = YH[sl], YA[sl]
    neu, b2h, b2a, rdd = NEU[sl], B2H[sl], B2A[sl], RDD[sl]
    extra = 3 if kind == "v3" else 0
    npar = 2 + 2 * N_T + extra

    def nll_grad(th):
        mu, eta = th[0], th[1]
        att, dfn = th[2 : 2 + N_T], th[2 + N_T : 2 + 2 * N_T]
        lh = mu + eta * neu + att[h] - dfn[a]
        la = mu + att[a] - dfn[h]
        if kind == "v3":
            g1, g2, g3 = th[2 + 2 * N_T], th[2 + 2 * N_T + 1], th[2 + 2 * N_T + 2]
            lh = lh + g1 * b2h + g2 * b2a + g3 * rdd
            la = la + g1 * b2a + g2 * b2h - g3 * rdd
        lh = np.clip(lh, -3.0, 3.5)
        la = np.clip(la, -3.0, 3.5)
        lamh, lama = np.exp(lh), np.exp(la)
        nll = -np.sum(w * (yh * lh - lamh + ya * la - lama)) + kappa * (
            np.sum(att**2) + np.sum(dfn**2)
        )
        if kind == "v3":
            nll += GAMMA_RIDGE * (g1**2 + g2**2 + g3**2)
        ch = w * (lamh - yh)
        ca = w * (lama - ya)
        grad = np.zeros_like(th)
        grad[0] = ch.sum() + ca.sum()
        grad[1] = np.sum(ch * neu)
        np.add.at(grad, 2 + h, ch)
        np.add.at(grad, 2 + a, ca)
        np.add.at(grad, 2 + N_T + a, -ch)
        np.add.at(grad, 2 + N_T + h, -ca)
        grad[2 : 2 + N_T] += 2 * kappa * att
        grad[2 + N_T : 2 + 2 * N_T] += 2 * kappa * dfn
        if kind == "v3":
            grad[2 + 2 * N_T] = np.sum(ch * b2h + ca * b2a) + 2 * GAMMA_RIDGE * g1
            grad[2 + 2 * N_T + 1] = np.sum(ch * b2a + ca * b2h) + 2 * GAMMA_RIDGE * g2
            grad[2 + 2 * N_T + 2] = np.sum(ch * rdd - ca * rdd) + 2 * GAMMA_RIDGE * g3
        return nll, grad

    if warm is not None and len(warm) == npar:
        th0, iters = warm, 150
    else:
        th0 = np.zeros(npar)
        th0[0] = math.log(3.05)
        iters = 600
    sol = minimize(
        lambda t: nll_grad(t),
        th0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": iters},
    )
    return sol.x


def unpack(th, kind):
    mu, eta = th[0], th[1]
    att = th[2 : 2 + N_T].copy()
    dfn = th[2 + N_T : 2 + 2 * N_T].copy()
    mu_c = mu + att.mean() - dfn.mean()
    att -= att.mean()
    dfn -= dfn.mean()
    gam = tuple(th[2 + 2 * N_T : 2 + 2 * N_T + 3]) if kind == "v3" else (0.0, 0.0, 0.0)
    return mu_c, eta, att, dfn, gam


def lam_pair(th, kind, i):
    """lambda dasar (pra-m_def) untuk laga indeks i dari parameter fit."""
    mu, eta, att, dfn, gam = unpack(th, kind)
    lh = mu + eta * NEU[i] + att[H[i]] - dfn[A[i]]
    la = mu + att[A[i]] - dfn[H[i]]
    if kind == "v3":
        lh += gam[0] * B2H[i] + gam[1] * B2A[i] + gam[2] * RDD[i]
        la += gam[0] * B2A[i] + gam[1] * B2H[i] - gam[2] * RDD[i]
    return math.exp(lh), math.exp(la)


# Lapisan OT/SO empiris (T2)
class OTLayer:
    """Fit expanding dari laga seri lampau: (d, ended_in, home_ml_win)."""

    def __init__(self):
        self.recs = []

    def fit_params(self):
        n_tied = len(self.recs)
        n_ot = sum(1 for r in self.recs if r[1] == "OT")
        so = [r for r in self.recs if r[1] == "SO"]
        ot = [r for r in self.recs if r[1] == "OT"]
        share_ot = (n_ot + 2.0) / (n_tied + 3.0)
        so_home = (sum(1 for r in so if r[2]) + SO_PRIOR_STRENGTH / 2.0) / (
            len(so) + SO_PRIOR_STRENGTH
        )
        a = b = 0.0
        if len(ot) >= 20:
            X = np.array([r[0] for r in ot])
            y = np.array([1.0 if r[2] else 0.0 for r in ot])
            ab = np.zeros(2)
            for _ in range(30):
                z = np.clip(ab[0] + ab[1] * X, -8, 8)
                p = 1 / (1 + np.exp(-z))
                g = np.array(
                    [
                        np.sum(p - y) + 2 * 3.0 * ab[0],
                        np.sum((p - y) * X) + 2 * 3.0 * ab[1],
                    ]
                )
                Wd = p * (1 - p)
                Hm = np.array(
                    [
                        [Wd.sum() + 6.0, np.sum(Wd * X)],
                        [np.sum(Wd * X), np.sum(Wd * X * X) + 6.0],
                    ]
                )
                try:
                    step = np.linalg.solve(Hm, g)
                except np.linalg.LinAlgError:
                    break
                ab = ab - step
                if np.max(np.abs(step)) < 1e-8:
                    break
            a, b = float(ab[0]), float(ab[1])
        return {
            "share_ot": share_ot,
            "so_home": so_home,
            "a": a,
            "b": b,
            "n_tied": n_tied,
            "n_ot": len(ot),
            "n_so": len(so),
        }

    def p_home_win_tie(self, d, params=None):
        pr = params or self.fit_params()
        p_ot = 1 / (1 + math.exp(-max(-8.0, min(8.0, pr["a"] + pr["b"] * d))))
        return pr["share_ot"] * p_ot + (1 - pr["share_ot"]) * pr["so_home"]

    def observe(self, d, ended_in, home_ml_win):
        self.recs.append((d, ended_in, home_ml_win))


# Elo (T7)
def elo_run(K, HADV):
    R = {t: 1500.0 for t in TEAMS}
    p_elo = np.full(N, np.nan)
    prev_season = None
    for i, g in enumerate(GAMES):
        if prev_season is not None and g["season"] != prev_season:
            R = {t: 1500.0 + ELO_KEEP * (r - 1500.0) for t, r in R.items()}
        prev_season = g["season"]
        h, a = g["home_abbrev"], g["away_abbrev"]
        hadv = 0.0 if g["neutral_site"] == "1" else HADV
        p = 1 / (1 + 10 ** (-((R[h] + hadv - R[a]) / 400.0)))
        p_elo[i] = p
        act = 1.0 if g["ml_h"] else 0.0
        R[h] += K * (act - p)
        R[a] -= K * (act - p)
    return p_elo, R


# Driver walk-forward untuk satu konfigurasi rating
def wf_lambdas(kind, hl, kappa, date_ords):
    """Untuk setiap tanggal di date_ords: fit dari laga sebelumnya, kembalikan
    dict idx_laga -> (lam_h, lam_a) DASAR (pra-m_def, pra-lapisan)."""
    out = {}
    warm = None
    k_end = 0
    for dord in date_ords:
        while k_end < N and GAMES[k_end]["ord"] < dord:
            k_end += 1
        th = fit_model(kind, k_end, dord, hl, kappa, warm)
        warm = th
        for i in DATE_GAMES[dord]:
            out[i] = lam_pair(th, kind, i)
    return out


ALL_DATES = DATES
P_ELO, ELO_R_FINAL = elo_run(ELO_K, ELO_H)

# Aliran v3 basis (konstanta terpilih + T2 + T6)
lam_v3 = wf_lambdas("v3", HL_STAR, KAPPA_STAR, ALL_DATES)
mh3, ma3 = MDEF
layer = OTLayer()
P_A = {}  # idx -> (p_ml, (p_rh, p_dr, p_ra), d)
for dord in ALL_DATES:
    params = layer.fit_params()
    todays = DATE_GAMES[dord]
    staged = []
    for i in todays:
        lh = lam_v3[i][0] * ma3[i]
        la = lam_v3[i][1] * mh3[i]
        mk = markets(lh, la, rho=RHO)
        d = math.log(lh) - math.log(la)
        p_tie_home = layer.p_home_win_tie(d, params)
        p_ml = mk["p_reg_h"] + mk["p_draw"] * p_tie_home
        P_A[i] = (p_ml, (mk["p_reg_h"], mk["p_draw"], mk["p_reg_a"]), d)
        staged.append(i)
    for i in staged:
        if GAMES[i]["reg"] == 1:
            layer.observe(P_A[i][2], GAMES[i]["ended_in"], GAMES[i]["ml_h"])
LAYER_FINAL = layer.fit_params()
print(f"Lapisan OT final: {LAYER_FINAL}", flush=True)


P_B = {i: blend_p(P_A[i][0], float(P_ELO[i]), W_STAR) for i in range(N)}


P_C = {i: sog_adjust(SOG_BETA, P_B[i], FD_FOR[i], FD_AG[i]) for i in range(N)}


# T1: kalibrasi bergulir
def fit_temperature(p_arr, y_arr):
    if len(p_arr) < CAL_MIN_HIST:
        return 1.0
    p = np.clip(np.array(p_arr), 1e-6, 1 - 1e-6)
    y = np.array(y_arr, float)
    z = np.log(p / (1 - p))
    best_t, best_ll = 1.0, np.inf
    for T in TEMP_GRID:
        q = 1 / (1 + np.exp(-z / T))
        q = np.clip(q, 1e-12, 1 - 1e-12)
        ll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if ll < best_ll:
            best_ll, best_t = ll, float(T)
    return best_t


def platt_fit(P, yidx):
    """One-vs-rest Platt pada logit p per kelas + normalisasi. Prior ke identitas."""
    n = len(P)
    if n < CAL_MIN_HIST:
        return np.ones(3), np.zeros(3)
    P = np.clip(np.array(P), 1e-6, 1 - 1e-6)
    Z = np.log(P / (1 - P))
    A = np.ones(3)
    B = np.zeros(3)
    for k in range(3):
        y = (np.array(yidx) == k).astype(float)
        z = Z[:, k]
        a, b = 1.0, 0.0
        for _ in range(25):
            s = 1 / (1 + np.exp(-np.clip(a * z + b, -30, 30)))
            ga = np.sum((s - y) * z) + 2 * PLATT_PRIOR * (a - 1)
            gb = np.sum(s - y) + 2 * PLATT_PRIOR * b
            wd = s * (1 - s)
            haa = np.sum(wd * z * z) + 2 * PLATT_PRIOR
            hab = np.sum(wd * z)
            hbb = np.sum(wd) + 2 * PLATT_PRIOR
            det = haa * hbb - hab * hab
            if abs(det) < 1e-9:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            a -= da
            b -= db
            if max(abs(da), abs(db)) < 1e-8:
                break
        A[k], B[k] = a, b
    return A, B


P_A_CAL = {}
P_B_CAL = {}
P_C_CAL = {}
hist = {
    "A_ml_p": [],
    "A_ml_y": [],
    "A_reg_p": [],
    "A_reg_y": [],
    "B_ml_p": [],
    "B_ml_y": [],
    "C_ml_p": [],
    "C_ml_y": [],
}
CAL_FINAL = {}
for dord in ALL_DATES:
    tA = fit_temperature(hist["A_ml_p"], hist["A_ml_y"])
    tB = fit_temperature(hist["B_ml_p"], hist["B_ml_y"])
    tC = fit_temperature(hist["C_ml_p"], hist["C_ml_y"])
    pA = platt_fit(hist["A_reg_p"], hist["A_reg_y"])
    CAL_FINAL = {
        "temp_A": tA,
        "temp_B": tB,
        "temp_C": tC,
        "platt_A_a": pA[0],
        "platt_A_b": pA[1],
    }
    for i in DATE_GAMES[dord]:
        P_A_CAL[i] = (
            apply_temperature(P_A[i][0], tA),
            platt_apply(P_A[i][1], pA[0], pA[1]),
        )
        P_B_CAL[i] = apply_temperature(P_B[i], tB)
        P_C_CAL[i] = apply_temperature(P_C[i], tC)
    for i in DATE_GAMES[dord]:
        hist["A_ml_p"].append(P_A[i][0])
        hist["A_ml_y"].append(GAMES[i]["ml_h"])
        hist["A_reg_p"].append(P_A[i][1])
        hist["A_reg_y"].append(GAMES[i]["reg"])
        hist["B_ml_p"].append(P_B[i])
        hist["B_ml_y"].append(GAMES[i]["ml_h"])
        hist["C_ml_p"].append(P_C[i])
        hist["C_ml_y"].append(GAMES[i]["ml_h"])


# Penerapan: laga hari ini
th_final = fit_model("v3", N, REF_ORD, HL_STAR, KAPPA_STAR, None)
mu_f, eta_f, att_f, dfn_f, gam_f = unpack(th_final, "v3")
snap_today = snapshot_for(REF_ORD)
if not snap_today:
    sys.exit(f"no team summary snapshot on or before {REF_DATE - timedelta(days=2)}")
for _aw, _hm, _utc, _gid in TARGETS:
    for _t in (_aw, _hm):
        if _t not in TIDX:
            sys.exit(f"fixture team {_t} not in games data")
        if _t not in snap_today:
            sys.exit(f"fixture team {_t} missing from team summary snapshot")
m_today, lg_sv_today = mdef_from_rows(snap_today, PRIOR_STAR)
last_ord = {}
for g in GAMES:
    last_ord[g["home_abbrev"]] = g["ord"]
    last_ord[g["away_abbrev"]] = g["ord"]

# kalibrasi final dari seluruh riwayat harness
TEMP_A_F = fit_temperature(hist["A_ml_p"], hist["A_ml_y"])
TEMP_B_F = fit_temperature(hist["B_ml_p"], hist["B_ml_y"])
TEMP_C_F = fit_temperature(hist["C_ml_p"], hist["C_ml_y"])
PLATT_A_F = platt_fit(hist["A_reg_p"], hist["A_reg_y"])
CAL_FINAL = {
    "temp_A": TEMP_A_F,
    "temp_B": TEMP_B_F,
    "temp_C": TEMP_C_F,
    "platt_A_a": PLATT_A_F[0],
    "platt_A_b": PLATT_A_F[1],
}

# Komponen kiper (T3)
CLUB = json.load(open(ARGS.club_stats))
_g_tot_sa = sum(x["shotsAgainst"] for c in CLUB.values() for x in c["goalies"])
_g_tot_sv = sum(x["saves"] for c in CLUB.values() for x in c["goalies"])
LG_SV_GOALIE = _g_tot_sv / _g_tot_sa


def shr_sv(saves, sa):
    return (saves + LG_SV_GOALIE * 800.0) / (sa + 800.0)


def goalie_profile(team):
    gs = CLUB[team]["goalies"]
    main = max(gs, key=lambda x: x["gamesStarted"])
    others = [x for x in gs if x is not main]
    gs_main = main["gamesStarted"]
    gs_bak = sum(x["gamesStarted"] for x in others)
    sv_main = shr_sv(main["saves"], main["shotsAgainst"])
    if others:
        sv_bak = shr_sv(sum(x["saves"] for x in others), sum(x["shotsAgainst"] for x in others))
    else:
        sv_bak = LG_SV_GOALIE
    bshare = gs_bak / (gs_main + gs_bak) if (gs_main + gs_bak) > 0 else 0.37
    return {
        "sv_main": sv_main,
        "sv_bak": sv_bak,
        "bshare": bshare,
        "main_name": main["lastName"]["default"],
        "main_starts": gs_main,
        "bak_starts": gs_bak,
    }


for _aw, _hm, _utc, _gid in TARGETS:
    for _t in (_aw, _hm):
        if _t not in CLUB:
            sys.exit(f"fixture team {_t} missing from club stats file {ARGS.club_stats}")
GPROF = {t: goalie_profile(t) for t in CLUB}
BSHARE_LG = float(np.median([p["bshare"] for p in GPROF.values()]))


def goalie_delta(team, is_b2b):
    """(delta gol untuk LAWAN, info): campuran starter malam ini vs yang
    sudah tercermin rata-rata pada situasi istirahat yang sama."""
    p = GPROF[team]
    base_b = B2B_BACKUP_BASE if is_b2b else RESTED_BACKUP_BASE
    p_b_tonight = min(0.97, max(0.05, base_b + (p["bshare"] - BSHARE_LG)))
    sv_tonight = (1 - p_b_tonight) * p["sv_main"] + p_b_tonight * p["sv_bak"]
    sv_assumed = (1 - base_b) * p["sv_main"] + base_b * p["sv_bak"]
    d_sv = sv_tonight - sv_assumed
    sa_rate = snap_today[team]["shotsAgainstPerGame"]
    return d_sv * sa_rate, {
        "p_backup_tonight": p_b_tonight,
        "p_backup_assumed": base_b,
        "d_sv": d_sv,
        "sv_main_shr": p["sv_main"],
        "sv_bak_shr": p["sv_bak"],
        "bshare_team": p["bshare"],
    }


def today_pipeline(lh, la):
    mk = markets(lh, la, rho=RHO)
    d = math.log(lh) - math.log(la)
    p_a = mk["p_reg_h"] + mk["p_draw"] * layer.p_home_win_tie(d, LAYER_FINAL)
    return mk, p_a


def today_final(lh, la, home, away):
    mk, p_a = today_pipeline(lh, la)
    p_elo = 1 / (1 + 10 ** (-((ELO_R_FINAL[home] + ELO_H - ELO_R_FINAL[away]) / 400.0)))
    p_blend = blend_p(p_a, p_elo, W_STAR)
    p_ml = apply_temperature(p_blend, TEMP_B_F)
    reg_cal = platt_apply((mk["p_reg_h"], mk["p_draw"], mk["p_reg_a"]), PLATT_A_F[0], PLATT_A_F[1])
    return mk, p_a, p_blend, p_ml, reg_cal


today_out = []
for aw, hm, utc, gid in TARGETS:
    ord_t = datetime.fromisoformat(utc.replace("Z", "+00:00")).date().toordinal()
    rest_h = max((ord_t - last_ord[hm]) - 1, 0)
    rest_a = max((ord_t - last_ord[aw]) - 1, 0)
    b2h, b2a = b2b(rest_h), b2b(rest_a)
    rdd = (min(rest_h, 3) - min(rest_a, 3)) / 3.0
    lh = (
        math.exp(
            mu_f
            + eta_f
            + att_f[TIDX[hm]]
            - dfn_f[TIDX[aw]]
            + gam_f[0] * b2h
            + gam_f[1] * b2a
            + gam_f[2] * rdd
        )
        * m_today[aw]
    )
    la = (
        math.exp(
            mu_f
            + att_f[TIDX[aw]]
            - dfn_f[TIDX[hm]]
            + gam_f[0] * b2a
            + gam_f[1] * b2h
            - gam_f[2] * rdd
        )
        * m_today[hm]
    )
    # T3: penyesuaian kiper (dibatasi +-4 poin pada probabilitas ML final)
    dg_h, info_h = goalie_delta(
        hm, rest_h == 0
    )  # gol yang dicegah/ditambah kiper kandang -> mengubah la
    dg_a, info_a = goalie_delta(aw, rest_a == 0)
    la_adj = max(la - dg_h, 0.3)
    lh_adj = max(lh - dg_a, 0.3)
    base_fin = today_final(lh, la, hm, aw)
    adj_fin = today_final(lh_adj, la_adj, hm, aw)
    s_used = 1.0
    if abs(adj_fin[3] - base_fin[3]) > GOALIE_CAP:
        lo, hi = 0.0, 1.0
        for _ in range(40):
            s = (lo + hi) / 2
            lh_s = math.exp(math.log(lh) + s * (math.log(lh_adj) - math.log(lh)))
            la_s = math.exp(math.log(la) + s * (math.log(la_adj) - math.log(la)))
            if abs(today_final(lh_s, la_s, hm, aw)[3] - base_fin[3]) > GOALIE_CAP:
                hi = s
            else:
                lo = s
        s_used = lo
        lh_adj = math.exp(math.log(lh) + s_used * (math.log(lh_adj) - math.log(lh)))
        la_adj = math.exp(math.log(la) + s_used * (math.log(la_adj) - math.log(la)))
        adj_fin = today_final(lh_adj, la_adj, hm, aw)
    mk, p_a, p_blend, p_ml, reg_cal = adj_fin
    # S1 (v4): lapisan SOG dgn fitur trailing keadaan akhir data + temp_C
    _season = (
        f"{REF_DATE.year}{REF_DATE.year + 1}"
        if REF_DATE.month >= 9
        else f"{REF_DATE.year - 1}{REF_DATE.year}"
    )
    _tf_h, _ta_h = SOG_STATE(hm, _season)
    _tf_a, _ta_a = SOG_STATE(aw, _season)
    fd_for_t = None if (_tf_h is None or _tf_a is None) else _tf_h - _tf_a
    fd_ag_t = None if (_ta_h is None or _ta_a is None) else _ta_h - _ta_a
    p_ml_v4 = apply_temperature(sog_adjust(SOG_BETA, p_blend, fd_for_t, fd_ag_t), TEMP_C_F)
    # S2 (v4): skenario totals kiper cadangan: hanya pasar total; lambda
    # lawan +0,14 bila starter tim itu cadangan terkonfirmasi (skenario,
    # bukan headline).
    BACKUP_LAM = 0.14
    tot_scen = {}
    for _nm, _dlh, _dla in (
        ("home_backup", 0.0, BACKUP_LAM),
        ("away_backup", BACKUP_LAM, 0.0),
        ("both_backup", BACKUP_LAM, BACKUP_LAM),
    ):
        _mk_s = markets(lh_adj + _dlh, la_adj + _dla, rho=RHO)
        tot_scen[_nm] = {"o55": _mk_s["o55"], "o65": _mk_s["o65"]}
    summ = snap_today
    sog_exp = (summ[hm]["shotsForPerGame"] + summ[aw]["shotsAgainstPerGame"]) / 2 + (
        summ[aw]["shotsForPerGame"] + summ[hm]["shotsAgainstPerGame"]
    ) / 2
    mk = dict(mk)
    mk.update(markets(lh_adj, la_adj, rho=RHO, sog_exp=sog_exp))
    main_rec4, alt_rec4 = recommend(mk, p_ml_v4, hm, aw)
    sog_note = None
    best_sog = max(
        (
            (f"SOG {'Over' if side == 'over' else 'Under'} {line}", v[side])
            for line, v in mk["sog_ladder"].items()
            for side in ("over", "under")
        ),
        key=lambda x: x[1],
    )
    if best_sog[1] >= 0.68:
        sog_note = {"pick": best_sog[0], "p": best_sog[1], "fair": 1 / best_sog[1]}
    today_out.append(
        {
            "id": gid,
            "utc": utc,
            "away": aw,
            "home": hm,
            "rest": {"home": rest_h, "away": rest_a},
            "lam_base": {"h": lh, "a": la},
            "lam_final": {"h": lh_adj, "a": la_adj},
            "goalie": {"home": info_h, "away": info_a, "cap_scale": s_used},
            "p_ml_v3_raw": p_a,
            "p_ml_v3_blend": p_blend,
            "p_ml_v3": p_ml,
            "p_ml_v4": p_ml_v4,
            "reg_v3": reg_cal,
            "sog_feat_today": {"for_diff": fd_for_t, "ag_diff": fd_ag_t},
            "totals_backup_scenarios": tot_scen,
            "markets": {
                k: mk[k]
                for k in (
                    "o55",
                    "o65",
                    "btts",
                    "p1_o15",
                    "tt_h_o25",
                    "tt_h_o35",
                    "tt_a_o25",
                    "tt_a_o35",
                )
            },
            "sog_exp": sog_exp,
            "sog_ladder": mk["sog_ladder"],
            "recommendation": main_rec4,
            "alternative": alt_rec4,
            "sog_note": sog_note,
        }
    )
    print(
        f"{aw} @ {hm}: ML v4 {p_ml_v4:.3f} | xG {la_adj:.2f}-{lh_adj:.2f} | "
        f"rec: {main_rec4['pick']} {main_rec4['p']:.1%}",
        flush=True,
    )


# Simpan
def conv(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.ndarray):
        return [conv(v) for v in o.tolist()]
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    return o


SO_N_FULL = sum(1 for g in GAMES if g["ended_in"] == "SO")
SO_HW_FULL = sum(1 for g in GAMES if g["ended_in"] == "SO" and g["ml_h"])
SO_POST_FULL = (SO_HW_FULL + SO_PRIOR_STRENGTH / 2.0) / (SO_N_FULL + SO_PRIOR_STRENGTH)
print(
    f"Lapisan SO data penuh: {SO_HW_FULL}/{SO_N_FULL} mentah "
    f"{SO_HW_FULL / SO_N_FULL:.4f} -> posterior {SO_POST_FULL:.4f}",
    flush=True,
)

OUT = {
    "v31_corrections": {
        "p1_share": P1_SHARE,
        "so_prior_strength": SO_PRIOR_STRENGTH,
        "so_counts_full": {
            "n_so": SO_N_FULL,
            "home_wins": SO_HW_FULL,
            "away_wins": SO_N_FULL - SO_HW_FULL,
            "raw": SO_HW_FULL / SO_N_FULL,
            "posterior": SO_POST_FULL,
        },
        "so_home_layer_final": LAYER_FINAL["so_home"],
    },
    "constants_chosen": {
        "half_life": HL_STAR,
        "kappa": KAPPA_STAR,
        "prior_sv": PRIOR_STAR,
    },
    "rho": {"chosen": RHO},
    "elo": {
        "K": ELO_K,
        "hadv": ELO_H,
        "keep": ELO_KEEP,
        "blend_w_model": W_STAR,
    },
    "ot_layer_final": LAYER_FINAL,
    "calibration_final": CAL_FINAL,
    "gamma_rest_final": {
        "b2b_own": gam_f[0],
        "b2b_opp": gam_f[1],
        "restdiff": gam_f[2],
    },
    "eta_home_final": eta_f,
    "mu_final": mu_f,
    "v4_sog_layer": SOG_LAYER,
    "today": today_out,
    "ratings_final": {
        t: {
            "att": float(att_f[TIDX[t]]),
            "def": float(dfn_f[TIDX[t]]),
            "m_def_today": m_today[t],
        }
        for t in TEAMS
    },
}
json.dump(conv(OUT), open(ARGS.output, "w"), indent=1)
print(f"saved {ARGS.output}", flush=True)
