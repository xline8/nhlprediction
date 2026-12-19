"""Pure pricing core for the NHL model.

Numbers in, numbers out. No file IO, no globals from the pipeline, so
these functions are unit-testable without NHL data. model_v4.py owns
loading, fitting and the walk-forward streams; this module owns the
probability arithmetic both production and tests share.
"""

import math

import numpy as np
from scipy.stats import poisson as pois_dist

P1_SHARE = 0.295  # first-period goal share (v3.1 correction K1)
SOG_LADDER = [51.5, 52.5, 53.5, 54.5, 56.5]
KGRID = np.arange(13)
_FACTORIALS = np.array([math.factorial(k) for k in KGRID])


def pois_pmf(lam):
    return np.exp(-lam) * lam**KGRID / _FACTORIALS


def markets(lam_h, lam_a, rho=0.0, sog_exp=None):
    """Market probabilities from expected goals, with Dixon-Coles rho."""
    M = np.outer(pois_pmf(lam_h), pois_pmf(lam_a))
    if rho != 0.0:
        M[0, 0] *= max(1 - lam_h * lam_a * rho, 0.001)
        M[1, 0] *= max(1 + lam_a * rho, 0.001)
        M[0, 1] *= max(1 + lam_h * rho, 0.001)
        M[1, 1] *= max(1 - rho, 0.001)
    M = M / M.sum()
    iu = np.tril_indices(13, -1)  # i>j: home win (rows are home goals)
    p_hw = float(M[iu].sum())
    p_aw = float(M.T[iu].sum())
    p_dr = float(np.trace(M))
    marg_h = M.sum(axis=1)
    marg_a = M.sum(axis=0)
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


def blend_p(pa, pe, w):
    """Log-space blend of two probabilities, weight w on the first."""
    la_ = w * math.log(pa) + (1 - w) * math.log(pe)
    lb_ = w * math.log(1 - pa) + (1 - w) * math.log(1 - pe)
    mx = max(la_, lb_)
    ea, eb = math.exp(la_ - mx), math.exp(lb_ - mx)
    return ea / (ea + eb)


def logit_of(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sog_adjust(beta, p_blend, fd_for, fd_ag):
    """S1 layer: adjust blended logit by trailing shots-on-goal diffs.

    Missing features count as 0, matching the frozen methodology.
    """
    z = beta[0] + beta[1] * logit_of(p_blend) + beta[2] * (fd_for or 0.0) + beta[3] * (fd_ag or 0.0)
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, z))))


def apply_temperature(p, T):
    z = logit_of(p) / T
    return 1 / (1 + math.exp(-z))


def platt_apply(triple, A, B):
    q = []
    for k in range(3):
        z = logit_of(triple[k])
        q.append(1 / (1 + math.exp(-(A[k] * z + B[k]))))
    s = sum(q)
    return tuple(v / s for v in q)


def recommend(mk, p_ml_h, home, away):
    """Highest-probability market at or below 0.78, plus an alternative
    from a different market family. Returns (main, alternative) dicts."""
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
