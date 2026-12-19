# NHL Prediction

I built this to price NHL games from the league's own data, then check whether the probabilities stayed honest on games the model had not seen. The production version is `model_v4.py`. It has run daily since 13 November 2026, mostly to price regulation team totals.

The short version: Poisson attack and defence ratings do the heavy lifting. Elo, rest, goalie save percentage, and recent shots on goal each add a smaller correction. Every correction had to earn its place on held-out games before it stayed.

## Results

Moneyline log loss, lower is better:

| Window | v3.1 | v4 |
|---|---:|---:|
| Combined test | 0.6821 | 0.6784 |
| Sealed 2025-26 season | 0.6875 | 0.6846 |

The 2025-26 season and the partial 2026-27 season were kept sealed while I chose constants on 2023-24 and 2024-25. Live grading is less flattering, as it should be. Through the 18 December 2026 card, 140 of 207 delivered team-total picks hit (67.6%) against a promised average near 69.2%. The model runs about 1.6 points overconfident live. I keep that number in the open because a model that hides its miss rate is just marketing.

One known defect: picks at 70% confidence or higher go wrong more often than the v3.1 stream did. I monitor it. I have not patched it with a quick fudge factor, because that would be fitting to the live sample I am supposed to be judged on.

## How v4 works

`model_v4.py` refits on every game date using only earlier games. The pieces, in the order they enter:

1. Log-linear Poisson ratings for attack and defence, fitted per game with time decay and ridge shrinkage toward the league average. Fitting the whole schedule at once adjusts for strength of schedule without a separate step.
2. Rest covariates inside the fit: own back-to-back, opponent back-to-back, and rest difference capped at three days.
3. A Dixon-Coles correction for low-scoring regulation draws.
4. An empirical overtime and shootout layer. Shootout home-win rate is shrunk toward 50% with a Beta prior worth 200 games, because one season of shootouts is mostly noise.
5. A log-space blend with Elo.
6. Rolling calibration: temperature scaling for moneyline, Platt scaling for regulation outcomes, both fitted only on past predictions from the same stream.
7. The v4 addition, a logistic layer on trailing-10 shots on goal. The defensive half carries about twice the weight of the offensive half. Coefficients were fitted once on the development seasons and frozen.

Goalies enter twice, carefully. Team save percentage is regressed toward the league mean before it adjusts defence ratings, so a hot month does not become a permanent rating. For the day's games, a probabilistic starter/backup mixture can move win probability by at most four points. A separate scenario prices team totals if a confirmed backup starts. The headline number never uses that scenario.

First-period goals use a frozen 29.5% share of expected goals. A later market test found that honest but nearly useless for picking, so it stays information only. The same test passed total and per-team shots-on-goal markets. Details are in `docs/market-tests-2026-12-17.md`.

## Files

- `model_v4.py`: production model and walk-forward harness. Writes `model_v4_out.json`.
- `model_v3_1.py`, `model_v3.py`: earlier streams, kept because v4 still computes v3.1 as its comparison line.
- `model_v2.py`: schedule-level Poisson fit. Its output file supplies the day's target games to v4.
- `model_run.py`: the first version, season aggregates only. It never passed a sealed-window gate and exists as a baseline.
- `data/pull_history.py`: pulls schedules and team summaries from the official NHL API, builds `data/games_all.csv`.
- `data/pull_goalies_starter.py`: pulls one boxscore per game into `data/boxscore_raw/`, extracts goalie lines.
- `data/build_team_sog.py`: builds `data/team_sog_all.csv` from those boxscores. Run it before `model_v4.py` whenever new boxscores land.
- `data/pull_asof_snapshots.py`: cumulative team summaries at weekly cutoffs, so save-percentage snapshots never peek at the game being priced.
- `docs/refit-2026-12-09.md`: the day I found 39 opening games missing from training data, restored them, and refit. Worth reading if you want to see how the data gets checked.

Raw pulls and generated outputs are gitignored. The full local workspace is about 900 MB, most of it boxscores and experiment logs. None of that belongs in a repo. The pull scripts rebuild what the model needs from the NHL API, which needs no key.

## Running it

```bash
pip install -r requirements.txt
python data/pull_history.py
python data/pull_asof_snapshots.py
python data/pull_goalies_starter.py
python data/build_team_sog.py
python model_v2.py
python model_v4.py
```

Two honest warnings. First, this is an operational snapshot, not a packaged library. `model_v2.py` carries a hardcoded `TARGETS` list for the day's games and `model_v4.py` a hardcoded `REF_ORD` reference date. Edit both before a run. Second, `model_run.py` and `model_v2.py` also read `schedules_raw.json`, `standings_raw.json`, `team_summary_raw.json`, and `club_stats_raw.json` from the repo root. Those come from the NHL API endpoints named in the scripts. I have not automated that refresh into one command yet.

If the NHL API refuses direct requests from your network, set `HTTPS_PROXY` and the pull scripts will use it on retry.

## What I rejected

The experiment log behind this model runs to hundreds of cycles. Most ideas died. Starter-versus-backup identity, referee effects, per-team first-period goal share, and goalie hot-hand features all failed their gates and stayed out. An expected-goals model built from 240,685 shots improved shot valuation but did not improve game prediction, so it does not feed v4. Keeping the rejects out is most of the work.
