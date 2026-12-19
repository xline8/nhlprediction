#!/usr/bin/env python3
"""
Research harness for NHL model v4 (grids, metrics, verdicts).
Production pricing lives in model_v4.py with frozen constants;
this script re-derives and audits those constants on demand.

NHL model v4: v3.1 + dual SOG layer (S1) + backup-goalie totals
scenario (S2). v3.1 base: v3 + two corrections from learning session 2
(ilmu-pemodelan-2.md).

WINDOW DISCIPLINE:
- DEVELOPMENT = 20232024 + 20242025 seasons (walk-forward; evaluation from
  2023-11-01 as warm-up). All constant/technique selection happens here.
- SEALED TEST = 20252026 season (full) + 20262027 (partial, second check).
  Not used to select anything; only the final v3 vs v2 verdict.

TECHNIQUES:
- v2 base: per-game log-linear Poisson fit + decay + ridge + team sv% regression.
- T5: grid half-life {14,28,56} x kappa {5,15,45} x sv% prior {400,800,1600},
  selected by walk-forward ML log loss on the development window (v2 reference
  OT layer 73/50-50 so selection isolates the rating constants),
  then frozen.
- T4: rest covariates INSIDE the fit: gamma_b2b_own, gamma_b2b_opp,
  gamma_restdiff (rest-day difference capped at 3, scaled /3).
- T6: one-parameter Dixon-Coles correction rho (grid -0.15..0.10), adopted
  only if development-window regulation log loss improves.
- T2: empirical OT/SO layer: OT-vs-SO share, SO home win rate,
  and logistic P(win OT) from the strength difference d = log lam_h - log lam_a;
  all fit expanding from past games within the same harness.
- T7: log-space ensemble with Elo (K & home advantage selected on
  development; cross-season regression 0.7 a priori); blend weight selected on
  development. v3-without-T7 ablation reported separately.
- T1: rolling calibration: temperature scaling (ML) + one-vs-rest Platt
  (regulation), fit only from past predictions of the same stream
  (minimum history 200 games; identity before that).
- T3 (today's games only): probabilistic goalie mix from
  club_stats_raw.json; adjustment capped at +-4 win-probability points.

v3.1 CORRECTIONS (user-approved; based on verified external+internal
evidence: NOT tuning on the test window):
- K1: P1_SHARE 0.31 -> 0.295 (Puckey, 24,000+ goals 2023-24 to 2025-26,
  cross-checked against dratings; recorded as PROVEN in ilmu-pemodelan-2.md).
  This constant only affects period-1 markets.
- K2: home shootout win probability shrunk Bayesianly toward
  0.50. Raw value in our data 160/299 = 0.535 (SE +-2.9 points) -
  too noisy to use raw. Prior: symmetric Beta centered at
  0.50 with strength SO_PRIOR_STRENGTH = 200 equivalent games (Beta(100,100);
  ilmu-pemodelan-2.md recommendation: "prior equivalent to ~200 SOs"). Full-data
  posterior = (160+100)/(299+200) = 260/499 = 0.521. Reason for strength 200:
  one season contains only ~90 SO games, so this prior demands evidence
  from more than two seasons before the SO rate moves far from 0.50.
  Inside the harness, the SO value is still computed expanding from past
  games only (anti-leak protocol identical to v3): the strong prior is what
  shrinks it on every date.
Apart from these two constants, model_v3_1.py is identical to model_v3.py;
stream/output-key names ('v3_full', 'p_ml_v3', etc.) are kept
from v3 so the v3 vs v3.1 comparison is clean (in the v3.1 output file,
fields named 'v3' hold v3.1 values).

v4 CHANGES (2026-11-13, user instruction "go implement it" on
WOW cycle 9 of the learning loop):
- S1: logistic SOG layer on top of the blend stream (P_B): logit adjusted
  by TWO trailing-10 features: SOG-for difference and SOG-against difference
  (home - away), exact trailing_feature semantics from cycles 2/9
  (mean of the last 10 games in the same season; min 5 games, otherwise
  fallback to the previous season's final mean; unavailable feature -> 0).
  Coefficients fit ONCE on the development seasons (20232024+20242025) then
  FROZEN; the v4 stream is then rolling-temperature calibrated with
  the identical T1 machinery. Basis: cycle 9: SOG-against ~2x stronger
  than SOG-for (z=-5.49 vs +3.54 vs plain Elo); combined ΔLL -0.0054
  vs plain Elo, holding across 6 splits (mean -0.0064).
- S2: backup-goalie totals scenario (today's-game output only,
  does NOT touch ML probabilities): if the confirmed starter is the
  backup, OPPONENT lambda +0.14 goals for total-market computation only
  (measured cycle 9: backups concede +0.147 home / +0.13 away;
  total +0.164 per backup after controls, t=+3.19). The v4 headline
  does not use this scenario.
Apart from S1/S2, this file is identical to model_v3_1.py; the v3.1
stream is still computed in full as a comparator (the 'v3_full' stream).

Harness protocol identical for all streams: rating refit on every
game date using only earlier-dated games; sv% snapshot uses
cutoff <= game date - 2 (ensuring the game itself is not in the snapshot).
"""

import bisect
import csv
import json
import math
import os
from collections import defaultdict
from datetime import date, datetime

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson as pois_dist

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

# A priori constants (not peeked from the test window)
GAMMA_SV = 0.5  # goalie luck regression (from v2)
M_MIN, M_MAX = 0.85, 1.18  # sv% multiplier bounds (from v2)
GAMMA_RIDGE = 25.0  # light ridge for the rest coefficients
P1_SHARE = 0.295  # period-1 goal share (v3.1 correction K1: 0.31 -> 0.295)
OT_DECIDE_V2 = 0.73  # v2 reference layer
GRID_HL = [14.0, 28.0, 56.0]
GRID_KAPPA = [5.0, 15.0, 45.0]
GRID_PRIOR = [400.0, 800.0, 1600.0]
DEV_SEASONS = ("20232024", "20242025")
DEV_EVAL_START = date(2023, 11, 1)
CAL_MIN_HIST = 200
TEMP_GRID = np.round(np.arange(0.50, 2.501, 0.02), 2)
PLATT_PRIOR = 10.0
ELO_KEEP = 0.7  # cross-season rating retention (538 practice)
ELO_GRID_K = [8.0, 16.0, 24.0]
ELO_GRID_H = [25.0, 40.0, 55.0]
RHO_GRID = [round(-0.15 + 0.01 * i, 2) for i in range(26)]  # -0.15 .. 0.10
W_GRID = [round(0.05 * i, 2) for i in range(21)]  # model weight 0..1
SOG_LADDER = [51.5, 52.5, 53.5, 54.5, 56.5]
GOALIE_CAP = 0.04  # goalie adjustment cap (probability points)
B2B_BACKUP_BASE = 0.63  # literature anchor (Edgehalla, via knowledge doc)
RESTED_BACKUP_BASE = 0.37
SO_PRIOR_STRENGTH = 200.0  # v3.1 correction K2: Beta(100,100) prior for P(home wins SO)

# Load data
rows = list(csv.DictReader(open(BASE + "data/games_all.csv")))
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
print(f"{N} games, {N_T} teams", flush=True)

# rest per team per game (UTC date; date difference - 1)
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

# Trailing SOG features (S1, v4)
# Exact trailing_feature semantics from cycles 2/9: per (team, season) keep
# the value history; trailing = mean of the last `window` games this season
# if >= min_n games, otherwise fall back to the previous season's final
# mean; unavailable -> None (the layer uses 0).
SOG_BY_GID = {}
for r in csv.DictReader(open(BASE + "data/team_sog_all.csv")):
    SOG_BY_GID[int(r["game_id"])] = (int(r["home_sog"]), int(r["away_sog"]))
SOG_WINDOW = 10
SOG_MIN_N = 5


def trailing_sog_features():
    """Return (fd_for, fd_ag, trail_state) per game index.

    fd_* = home - away trailing-mean difference (or None).
    trail_state: function (team, current season) -> (for, ag) for upcoming
    games, using the state after all games in GAMES."""
    hist_f = defaultdict(list)  # (team, season) -> [sog_for, ...]
    hist_a = defaultdict(list)  # (team, season) -> [sog_against, ...]
    prev_f = {}  # team -> previous season's final mean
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
    f"SOG features: for available {sum(v is not None for v in FD_FOR)}/{N}, "
    f"against {sum(v is not None for v in FD_AG)}/{N}",
    flush=True,
)

# Snapshot sv%
SNAP = json.load(open(BASE + "data/team_summary_asof_all.json"))
SNAP_DATES = sorted(date.fromisoformat(k).toordinal() for k in SNAP)
SNAP_BY_ORD = {date.fromisoformat(k).toordinal(): v for k, v in SNAP.items()}


def snapshot_for(ord_d):
    """Latest snapshot with cutoff <= game date - 2 (anti-leak)."""
    j = bisect.bisect_right(SNAP_DATES, ord_d - 2) - 1
    return SNAP_BY_ORD[SNAP_DATES[j]] if j >= 0 else None


def mdef_from_rows(snap, prior):
    """dict abbrev -> defensive multiplier; also league sv."""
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
        ga_act = max(r["goalsAgainst"] / gp, 0.25)  # early-season anti-divide-by-zero floor
        m[t] = float(min(M_MAX, max(M_MIN, (ga_exp / ga_act) ** GAMMA_SV)))
    return m, lg_sv


# m_def per game per prior (computed once; snapshot per game date)
GAME_SNAP = [snapshot_for(g["ord"]) for g in GAMES]
MDEF = {}
for prior in GRID_PRIOR:
    mh = np.ones(N)
    ma = np.ones(N)
    cache = {}
    for i, g in enumerate(GAMES):
        key = (g["ord"],)
        if key not in cache:
            cache[key] = mdef_from_rows(GAME_SNAP[i], prior)[0]
        m = cache[key]
        mh[i] = m[g["home_abbrev"]]
        ma[i] = m[g["away_abbrev"]]
    MDEF[prior] = (mh, ma)
print("m_def per prior done", flush=True)


# Fit rating
def fit_model(kind, k_end, ref_ord, hl, kappa, warm):
    """Fit from games [0, k_end). kind: 'plain' (v2) or 'v3' (+rest covariates)."""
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
    """Base lambda (pre-m_def) for game index i from the fit parameters."""
    mu, eta, att, dfn, gam = unpack(th, kind)
    lh = mu + eta * NEU[i] + att[H[i]] - dfn[A[i]]
    la = mu + att[A[i]] - dfn[H[i]]
    if kind == "v3":
        lh += gam[0] * B2H[i] + gam[1] * B2A[i] + gam[2] * RDD[i]
        la += gam[0] * B2A[i] + gam[1] * B2H[i] - gam[2] * RDD[i]
    return math.exp(lh), math.exp(la)


def rest_factor_v2(rest):
    if rest == 0:
        return 0.95
    if rest is not None and rest >= 3:
        return 1.01
    return 1.0


# Markets from the Poisson matrix
KGRID = np.arange(13)


def pois_pmf(lam):
    return np.exp(-lam) * lam**KGRID / np.array([math.factorial(k) for k in KGRID])


def markets(lam_h, lam_a, rho=0.0, sog_exp=None):
    M = np.outer(pois_pmf(lam_h), pois_pmf(lam_a))
    if rho != 0.0:
        M[0, 0] *= max(1 - lam_h * lam_a * rho, 0.001)
        M[1, 0] *= max(1 + lam_a * rho, 0.001)
        M[0, 1] *= max(1 + lam_h * rho, 0.001)
        M[1, 1] *= max(1 - rho, 0.001)
    M = M / M.sum()
    iu = np.tril_indices(13, -1)  # i>j: home win (row=home)
    p_hw = float(M[iu].sum())
    p_aw = float(M.T[iu].sum())
    p_dr = float(np.trace(M))
    marg_h = M.sum(axis=1)
    marg_a = M.sum(axis=0)
    # total distribution computed directly from the matrix (also valid after DC)
    tot = np.array([sum(M[i, t - i] for i in range(13) if 0 <= t - i < 13) for t in range(25)])

    def over(dist, line):
        return float(sum(p for t, p in enumerate(dist) if t > line))

    def team_over(marg, line):
        return float(sum(p for k, p in enumerate(marg) if k > line))

    out = {
        "lam_h": lam_h,
        "lam_a": lam_a,
        "p_reg_h": p_hw,
        "p_draw": p_dr,
        "p_reg_a": p_aw,
        "o55": over(tot, 5.5),
        "o65": over(tot, 6.5),
        "btts": float((1 - marg_h[0]) * (1 - marg_a[0])),
        "p1_o15": float(1 - pois_dist.cdf(1, (lam_h + lam_a) * P1_SHARE)),
        "tt_h_o25": team_over(marg_h, 2.5),
        "tt_h_o35": team_over(marg_h, 3.5),
        "tt_a_o25": team_over(marg_a, 2.5),
        "tt_a_o35": team_over(marg_a, 3.5),
        "dist_tot": tot,
    }
    if sog_exp is not None:
        out["sog_exp"] = sog_exp
        out["sog_ladder"] = {}
        for line in SOG_LADDER:
            p_over = float(1 - pois_dist.cdf(int(line - 0.5), sog_exp))
            out["sog_ladder"][str(line)] = {"over": p_over, "under": 1 - p_over}
    return out


def ml_v2_layer(mk):
    rel_h = (
        mk["p_reg_h"] / (mk["p_reg_h"] + mk["p_reg_a"])
        if (mk["p_reg_h"] + mk["p_reg_a"]) > 0
        else 0.5
    )
    p_ml_h = mk["p_reg_h"] + mk["p_draw"] * (OT_DECIDE_V2 * rel_h + (1 - OT_DECIDE_V2) * 0.5)
    return p_ml_h


# Empirical OT/SO layer (T2)
class OTLayer:
    """Expanding fit from past tied games: (d, ended_in, home_ml_win)."""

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


def logloss_bin(p, y):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -math.log(p if y else 1 - p)


# development evaluation game indices
DEV_IDX = [i for i, g in enumerate(GAMES) if g["season"] in DEV_SEASONS]
DEV_EVAL_IDX = [i for i in DEV_IDX if GAMES[i]["d"] >= DEV_EVAL_START]
TEST_IDX = [i for i, g in enumerate(GAMES) if g["season"] not in DEV_SEASONS]

# select Elo parameters from the development window only
elo_choice = None
for K in ELO_GRID_K:
    for HADV in ELO_GRID_H:
        pe, _ = elo_run(K, HADV)
        ll = np.mean([logloss_bin(pe[i], GAMES[i]["ml_h"]) for i in DEV_EVAL_IDX])
        print(f"Elo K={K} H={HADV}: LL ML dev = {ll:.4f}", flush=True)
        if elo_choice is None or ll < elo_choice[0]:
            elo_choice = (ll, K, HADV)
_, ELO_K, ELO_H = elo_choice
P_ELO, ELO_R_FINAL = elo_run(ELO_K, ELO_H)
print(f"Elo selected: K={ELO_K}, HADV={ELO_H}", flush=True)


# Walk-forward driver for one rating configuration
def wf_lambdas(kind, hl, kappa, date_ords):
    """For each date in date_ords: fit from earlier games, return
    dict game_idx -> BASE (lam_h, lam_a) (pre-m_def, pre-layer)."""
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


DEV_DATES = sorted({GAMES[i]["ord"] for i in DEV_IDX})
ALL_DATES = DATES

# T5: grid on the development window
print("T5 grid (development)", flush=True)
grid_results = []
lam_cache = {}
for hl in GRID_HL:
    for kappa in GRID_KAPPA:
        lams = wf_lambdas("v3", hl, kappa, DEV_DATES)
        lam_cache[(hl, kappa)] = lams
        for prior in GRID_PRIOR:
            mh, ma = MDEF[prior]
            ll_ml = ll_rg = 0.0
            for i in DEV_EVAL_IDX:
                lh = lams[i][0] * ma[i]
                la = lams[i][1] * mh[i]
                mk = markets(lh, la)
                p_ml = ml_v2_layer(mk)
                ll_ml += logloss_bin(p_ml, GAMES[i]["ml_h"])
                pr = (mk["p_reg_h"], mk["p_draw"], mk["p_reg_a"])
                ll_rg += -math.log(max(pr[GAMES[i]["reg"]], 1e-12))
            n = len(DEV_EVAL_IDX)
            grid_results.append(
                {
                    "half_life": hl,
                    "kappa": kappa,
                    "prior": prior,
                    "ll_ml_dev": ll_ml / n,
                    "ll_reg_dev": ll_rg / n,
                }
            )
            print(
                f"hl={hl} k={kappa} prior={prior}: LL ML {ll_ml / n:.4f} LL reg {ll_rg / n:.4f}",
                flush=True,
            )
best = min(grid_results, key=lambda r: r["ll_ml_dev"])
HL_STAR, KAPPA_STAR, PRIOR_STAR = best["half_life"], best["kappa"], best["prior"]
print(
    f"T5 selected: half-life={HL_STAR}, kappa={KAPPA_STAR}, prior={PRIOR_STAR} "
    f"(LL ML dev {best['ll_ml_dev']:.4f})",
    flush=True,
)

# T6: Dixon-Coles test on development
print("T6 Dixon-Coles (development)", flush=True)
lams_star_dev = lam_cache[(HL_STAR, KAPPA_STAR)]
mh_s, ma_s = MDEF[PRIOR_STAR]
rho_rows = []
for rho in RHO_GRID:
    ll_rg = 0.0
    ok = True
    for i in DEV_EVAL_IDX:
        lh = lams_star_dev[i][0] * ma_s[i]
        la = lams_star_dev[i][1] * mh_s[i]
        if rho > 0 and (1 - lh * la * rho) <= 0:
            ok = False
            break
        mk = markets(lh, la, rho=rho)
        pr = (mk["p_reg_h"], mk["p_draw"], mk["p_reg_a"])
        ll_rg += -math.log(max(pr[GAMES[i]["reg"]], 1e-12))
    rho_rows.append({"rho": rho, "ll_reg_dev": (ll_rg / len(DEV_EVAL_IDX)) if ok else None})
valid_rho = [r for r in rho_rows if r["ll_reg_dev"] is not None]
base_rho = next(r for r in valid_rho if r["rho"] == 0.0)
best_rho = min(valid_rho, key=lambda r: r["ll_reg_dev"])
RHO = best_rho["rho"] if best_rho["ll_reg_dev"] < base_rho["ll_reg_dev"] else 0.0
print(
    f"T6: LL reg rho=0: {base_rho['ll_reg_dev']:.4f}; best rho="
    f"{best_rho['rho']} ({best_rho['ll_reg_dev']:.4f}) -> RHO used = {RHO}",
    flush=True,
)


# v2 stream (frozen recipe) on all dates
print("v2 stream (full walk-forward)", flush=True)
lam_v2 = wf_lambdas("plain", 28.0, 15.0, ALL_DATES)
mh2, ma2 = MDEF[800.0]
P_V2 = {}
for i, g in enumerate(GAMES):
    lh = lam_v2[i][0] * rest_factor_v2(g["rest_home_abbrev"]) * ma2[i]
    la = lam_v2[i][1] * rest_factor_v2(g["rest_away_abbrev"]) * mh2[i]
    mk = markets(lh, la)
    P_V2[i] = (ml_v2_layer(mk), (mk["p_reg_h"], mk["p_draw"], mk["p_reg_a"]))

# v3 base stream (selected constants + T2 + T6)
print("v3.1 base stream (full walk-forward)", flush=True)
lam_v3 = wf_lambdas("v3", HL_STAR, KAPPA_STAR, ALL_DATES)
mh3, ma3 = MDEF[PRIOR_STAR]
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
print(f"Final OT layer: {LAYER_FINAL}", flush=True)


# T7: blend weight selected on development
def blend_p(pa, pe, w):
    la_ = w * math.log(pa) + (1 - w) * math.log(pe)
    lb_ = w * math.log(1 - pa) + (1 - w) * math.log(1 - pe)
    mx = max(la_, lb_)
    ea, eb = math.exp(la_ - mx), math.exp(lb_ - mx)
    return ea / (ea + eb)


w_rows = []
for w in W_GRID:
    ll = np.mean(
        [
            logloss_bin(blend_p(P_A[i][0], float(P_ELO[i]), w), GAMES[i]["ml_h"])
            for i in DEV_EVAL_IDX
        ]
    )
    w_rows.append({"w_model": w, "ll_ml_dev": float(ll)})
W_STAR = min(w_rows, key=lambda r: r["ll_ml_dev"])["w_model"]
print(
    f"T7: selected model weight w={W_STAR} "
    f"(LL dev {min(w_rows, key=lambda r: r['ll_ml_dev'])['ll_ml_dev']:.4f})",
    flush=True,
)
P_B = {i: blend_p(P_A[i][0], float(P_ELO[i]), W_STAR) for i in range(N)}


# S1: SOG layer on top of the blend (v4)
def irls_logit(X, y, iters=50):
    """IRLS logistic regression. X includes the intercept column. -> (beta, se)."""
    X = np.array(X, float)
    y = np.array(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        z = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p)
        XtWX = (X * W[:, None]).T @ X
        grad = X.T @ (y - p)
        try:
            step = np.linalg.solve(XtWX + 1e-9 * np.eye(len(beta)), grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    z = np.clip(X @ beta, -30, 30)
    p = 1 / (1 + np.exp(-z))
    W = p * (1 - p)
    XtWX = (X * W[:, None]).T @ X
    cov = np.linalg.inv(XtWX + 1e-9 * np.eye(len(beta)))
    return beta, np.sqrt(np.diag(cov))


def logit_of(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


_sog_fit_idx = [
    i
    for i in range(N)
    if GAMES[i]["season"] in DEV_SEASONS and FD_FOR[i] is not None and FD_AG[i] is not None
]
_Xs = [[1.0, logit_of(P_B[i]), FD_FOR[i], FD_AG[i]] for i in _sog_fit_idx]
_ys = [1.0 if GAMES[i]["ml_h"] else 0.0 for i in _sog_fit_idx]
SOG_BETA, SOG_SE = irls_logit(_Xs, _ys)
SOG_LAYER = {
    "n_fit": len(_sog_fit_idx),
    "b0": float(SOG_BETA[0]),
    "a_logit": float(SOG_BETA[1]),
    "b_for": float(SOG_BETA[2]),
    "b_ag": float(SOG_BETA[3]),
    "se": [float(v) for v in SOG_SE],
    "z_for": float(SOG_BETA[2] / SOG_SE[2]),
    "z_ag": float(SOG_BETA[3] / SOG_SE[3]),
}
print(
    f"S1 SOG layer (dev fit n={SOG_LAYER['n_fit']}): "
    f"a={SOG_LAYER['a_logit']:.3f} b_for={SOG_LAYER['b_for']:+.4f} "
    f"(z={SOG_LAYER['z_for']:+.2f}) b_ag={SOG_LAYER['b_ag']:+.4f} "
    f"(z={SOG_LAYER['z_ag']:+.2f})",
    flush=True,
)


def sog_adjust(p_blend, fd_for, fd_ag):
    z = (
        SOG_BETA[0]
        + SOG_BETA[1] * logit_of(p_blend)
        + SOG_BETA[2] * (fd_for or 0.0)
        + SOG_BETA[3] * (fd_ag or 0.0)
    )
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


P_C = {i: sog_adjust(P_B[i], FD_FOR[i], FD_AG[i]) for i in range(N)}


# T1: rolling calibration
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


def apply_temperature(p, T):
    p = min(max(p, 1e-6), 1 - 1e-6)
    z = math.log(p / (1 - p)) / T
    return 1 / (1 + math.exp(-z))


def platt_fit(P, yidx):
    """One-vs-rest Platt on per-class logit p + normalization. Prior toward identity."""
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


def platt_apply(triple, A, B):
    q = []
    for k in range(3):
        p = min(max(triple[k], 1e-6), 1 - 1e-6)
        z = math.log(p / (1 - p))
        q.append(1 / (1 + math.exp(-(A[k] * z + B[k]))))
    s = sum(q)
    return tuple(v / s for v in q)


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
print("Rolling calibration done", flush=True)


# Metrics
def metrics(idxs, get):
    ll_ml = br_ml = ll_rg = br_rg = pw = 0.0
    wrong70 = 0
    for i in idxs:
        p_ml, pr = get(i)
        y = GAMES[i]["ml_h"]
        reg = GAMES[i]["reg"]
        p_win = p_ml if y else 1 - p_ml
        ll_ml += -math.log(max(p_win, 1e-12))
        br_ml += (p_ml - (1.0 if y else 0.0)) ** 2
        pw += p_win
        ll_rg += -math.log(max(pr[reg], 1e-12))
        br_rg += sum((pr[k] - (1.0 if k == reg else 0.0)) ** 2 for k in range(3))
        if max(p_ml, 1 - p_ml) >= 0.70 and ((p_ml >= 0.5) != y):
            wrong70 += 1
    n = len(idxs)
    return {
        "n": n,
        "logloss_ml": ll_ml / n,
        "brier_ml": br_ml / n,
        "logloss_reg": ll_rg / n,
        "brier_reg": br_rg / n,
        "mean_p_winner": pw / n,
        "wrong70": wrong70,
    }


WINDOWS = {
    "dev_eval": DEV_EVAL_IDX,
    "test_20252026": [i for i in TEST_IDX if GAMES[i]["season"] == "20252026"],
    "test_20262027": [i for i in TEST_IDX if GAMES[i]["season"] == "20262027"],
    "test_all": TEST_IDX,
}
STREAMS = {
    "v2": lambda i: P_V2[i],
    "v3_noT7_raw": lambda i: (P_A[i][0], P_A[i][1]),
    "v3_noT7": lambda i: P_A_CAL[i],
    "v3_full_raw": lambda i: (P_B[i], P_A[i][1]),
    "v3_full": lambda i: (P_B_CAL[i], P_A_CAL[i][1]),
    "v4_raw": lambda i: (P_C[i], P_A[i][1]),
    "v4": lambda i: (P_C_CAL[i], P_A_CAL[i][1]),
}
METRICS = {wn: {sn: metrics(idxs, STREAMS[sn]) for sn in STREAMS} for wn, idxs in WINDOWS.items()}
for wn, mm in METRICS.items():
    for sn, m in mm.items():
        print(
            f"{wn} {sn}: LL ML {m['logloss_ml']:.4f} Brier {m['brier_ml']:.4f} "
            f"LL reg {m['logloss_reg']:.4f} wrong>=70%: {m['wrong70']}",
            flush=True,
        )

VERDICT_ADOPT = (
    METRICS["test_all"]["v3_full"]["logloss_ml"] < METRICS["test_all"]["v2"]["logloss_ml"]
)
print(
    f"VERDICT internal: v3.1-full "
    f"{'BETTER than' if VERDICT_ADOPT else 'NOT better than'} v2 "
    f"(test ML LL v3.1 {METRICS['test_all']['v3_full']['logloss_ml']:.4f} vs "
    f"v2 {METRICS['test_all']['v2']['logloss_ml']:.4f})",
    flush=True,
)

# v4 vs v3.1 verdict (pre-registered gate): adopt if combined test ML LL
# improves AND the sealed 2025-26 season does not worsen by > +0.002.
_d_all = METRICS["test_all"]["v4"]["logloss_ml"] - METRICS["test_all"]["v3_full"]["logloss_ml"]
_d_seal = (
    METRICS["test_20252026"]["v4"]["logloss_ml"] - METRICS["test_20252026"]["v3_full"]["logloss_ml"]
)
_d_2627 = (
    METRICS["test_20262027"]["v4"]["logloss_ml"] - METRICS["test_20262027"]["v3_full"]["logloss_ml"]
)
VERDICT_V4 = bool(_d_all < 0 and _d_seal <= 0.002)
print(
    f"VERDICT v4 vs v3.1: combined ΔML LL {_d_all:+.4f} | sealed "
    f"{_d_seal:+.4f} | 2026-27 {_d_2627:+.4f} -> "
    f"{'ADOPT' if VERDICT_V4 else 'DO NOT ADOPT'}",
    flush=True,
)


# Application: today's games (Tuesday 15 Dec 2026 WIB, US date 14 Dec)
print("today's games", flush=True)
V2OUT = json.load(open(BASE + "model_v2_out.json"))
TARGETS = [(t["away"], t["home"], t["utc"], t["id"]) for t in V2OUT["today"]]
V2_TODAY = {(t["away"], t["home"]): t for t in V2OUT["today"]}

REF_ORD = date(2026, 12, 18).toordinal()
th_final = fit_model("v3", N, REF_ORD, HL_STAR, KAPPA_STAR, None)
mu_f, eta_f, att_f, dfn_f, gam_f = unpack(th_final, "v3")
snap_today = snapshot_for(REF_ORD)
m_today, lg_sv_today = mdef_from_rows(snap_today, PRIOR_STAR)
last_ord = {}
for g in GAMES:
    last_ord[g["home_abbrev"]] = g["ord"]
    last_ord[g["away_abbrev"]] = g["ord"]

# final calibration from the full harness history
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

# Goalie component (T3)
CLUB = json.load(open(BASE + "club_stats_raw.json"))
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


GPROF = {t: goalie_profile(t) for t in CLUB}
BSHARE_LG = float(np.median([p["bshare"] for p in GPROF.values()]))


def goalie_delta(team, is_b2b):
    """(goal delta for the OPPONENT, info): tonight's starter mix vs what
    is already reflected on average in the same rest situation."""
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


def recommend(mk, p_ml_h, home, away):
    cands = [
        (f"Moneyline {home} (incl. OT/SO)", "ML", p_ml_h),
        (f"Moneyline {away} (incl. OT/SO)", "ML", 1 - p_ml_h),
        ("Total goals Over 5.5", "TOT", mk["o55"]),
        ("Total goals Under 5.5", "TOT", 1 - mk["o55"]),
        ("Total goals Over 6.5", "TOT", mk["o65"]),
        ("Total goals Under 6.5", "TOT", 1 - mk["o65"]),
        ("BTTS Yes", "BTTS", mk["btts"]),
        ("BTTS No", "BTTS", 1 - mk["btts"]),
        ("Period 1 Over 1.5", "P1", mk["p1_o15"]),
        ("Period 1 Under 1.5", "P1", 1 - mk["p1_o15"]),
        (f"Team total {home} Over 2.5", "TT", mk["tt_h_o25"]),
        (f"Team total {home} Under 3.5", "TT", 1 - mk["tt_h_o35"]),
        (f"Team total {away} Over 2.5", "TT", mk["tt_a_o25"]),
        (f"Team total {away} Under 3.5", "TT", 1 - mk["tt_a_o35"]),
    ]
    pool = [c for c in cands if c[2] <= 0.78]
    strong = [c for c in pool if c[2] >= 0.55]
    main = max(strong or pool, key=lambda c: c[2])
    alts = [c for c in pool if c[1] != main[1] and c[2] >= 0.52]
    alt = max(alts, key=lambda c: c[2]) if alts else None

    def fmt(c):
        return {"pick": c[0], "p": c[2], "fair": 1.0 / c[2]} if c else None

    return fmt(main), fmt(alt)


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
    # T3: goalie adjustment (capped at +-4 points on final ML probability)
    dg_h, info_h = goalie_delta(
        hm, rest_h == 0
    )  # goals prevented/added by the home goalie -> changes la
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
    # S1 (v4): SOG layer with end-of-data trailing features + temp_C
    _tf_h, _ta_h = SOG_STATE(hm, "20262027")
    _tf_a, _ta_a = SOG_STATE(aw, "20262027")
    fd_for_t = None if (_tf_h is None or _tf_a is None) else _tf_h - _tf_a
    fd_ag_t = None if (_ta_h is None or _ta_a is None) else _ta_h - _ta_a
    p_ml_v4 = apply_temperature(sog_adjust(p_blend, fd_for_t, fd_ag_t), TEMP_C_F)
    # S2 (v4): backup-goalie totals scenario: total markets only; opponent
    # lambda +0.14 if that team's starter is a confirmed backup (scenario,
    # not the headline).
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
    main_rec, alt_rec = recommend(mk, p_ml, hm, aw)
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
    v2t = V2_TODAY[(aw, hm)]["v2"]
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
            "p_ml_v2": v2t["p_ml_h"],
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
            "recommendation_v3_1": main_rec,
            "alternative_v3_1": alt_rec,
            "sog_note": sog_note,
        }
    )
    print(
        f"{aw} @ {hm}: ML v2 {v2t['p_ml_h']:.3f} -> v3.1 {p_ml:.3f} -> "
        f"v4 {p_ml_v4:.3f} | xG {la_adj:.2f}-{lh_adj:.2f} | "
        f"rec v4: {main_rec4['pick']} {main_rec4['p']:.1%}",
        flush=True,
    )


# Save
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
    f"Full-data SO layer: {SO_HW_FULL}/{SO_N_FULL} raw "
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
    "grid": grid_results,
    "rho": {"chosen": RHO, "rows": rho_rows, "ll_reg_rho0": base_rho["ll_reg_dev"]},
    "elo": {
        "K": ELO_K,
        "hadv": ELO_H,
        "keep": ELO_KEEP,
        "blend_w_model": W_STAR,
        "w_rows": w_rows,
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
    "metrics": METRICS,
    "verdict_adopt_v3": bool(VERDICT_ADOPT),
    "v4_sog_layer": SOG_LAYER,
    "verdict_adopt_v4": bool(VERDICT_V4),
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
json.dump(conv(OUT), open(BASE + "model_v4_research_out.json", "w"), indent=1)
print("saved model_v4_research_out.json", flush=True)
