# NHL Prediction

I built this to price NHL games from the league's own data, then check whether the probabilities stayed honest on games the model had not seen. The production version is v4. It has run daily since 13 November 2026, mostly to price regulation team totals.

Poisson attack and defence ratings do the heavy lifting. Elo, rest, goalie save percentage, and recent shots on goal each add a smaller correction. Every correction had to earn its place on held-out games before it stayed.

## Quick links

- [Results](#results)
- [How v4 works](#how-v4-works)
- [Prerequisites](#prerequisites)
- [Install](#install)
- [Usage](#usage)
- [Tests](#tests)
- [Repository layout](#repository-layout)
- [What I rejected](#what-i-rejected)
- [Author](#author)

## Results

Moneyline log loss, lower is better:

| Window | v3.1 | v4 |
|---|---:|---:|
| Combined test | 0.6821 | 0.6784 |
| Sealed 2025-26 season | 0.6875 | 0.6846 |

The 2025-26 season and the partial 2026-27 season were kept sealed while I chose constants on 2023-24 and 2024-25. Live grading is less flattering, as it should be. Through the 18 December 2026 card, 140 of 207 delivered team-total picks hit (67.6%) against a promised average near 69.2%. The model runs about 1.6 points overconfident live. I keep that number in the open because a model that hides its miss rate is just marketing.

One known defect: picks at 70% confidence or higher go wrong more often than the v3.1 stream did. I monitor it. I have not patched it with a quick fudge factor, because that would be fitting to the live sample I am supposed to be judged on.

## How v4 works

The model refits on every game date using only earlier games. The pieces, in the order they enter:

1. Log-linear Poisson ratings for attack and defence, fitted per game with time decay and ridge shrinkage toward the league average. Fitting the whole schedule at once adjusts for strength of schedule without a separate step.
2. Rest covariates inside the fit: own back-to-back, opponent back-to-back, and rest difference capped at three days.
3. A Dixon-Coles correction for low-scoring regulation draws.
4. An empirical overtime and shootout layer. Shootout home-win rate is shrunk toward 50% with a Beta prior worth 200 games, because one season of shootouts is mostly noise.
5. A log-space blend with Elo.
6. Rolling calibration: temperature scaling for moneyline, Platt scaling for regulation outcomes, both fitted only on past predictions from the same stream.
7. The v4 addition, a logistic layer on trailing-10 shots on goal. The defensive half carries about twice the weight of the offensive half. Coefficients were fitted once on the development seasons and frozen.

Goalies enter twice, carefully. Team save percentage is regressed toward the league mean before it adjusts defence ratings, so a hot month does not become a permanent rating. For the day's games, a probabilistic starter/backup mixture can move win probability by at most four points. A separate scenario prices team totals if a confirmed backup starts. The headline number never uses that scenario.

First-period goals use a frozen 29.5% share of expected goals. A later market test found that honest but nearly useless for picking, so it stays information only. The same test passed total and per-team shots-on-goal markets. Details are in `docs/market-tests-2026-12-17.md`.

Constants selected on the development window are frozen in `models/model_v4.py`. The grids that selected them, the metrics, and the adoption verdicts live in `models/research_v4.py`, which re-derives and audits them on demand. Production does not re-run research to price a game. Rolling quantities are not frozen: calibration, the overtime layer, Elo ratings, and the final fit update as games accumulate.

## Prerequisites

- Python 3.11 or newer
- No API key. Data comes from the official NHL API.

## Install

```sh
git clone https://github.com/xline8/nhlprediction.git
cd nhlprediction
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Repository layout

- `models/model_v4.py`: production pricer. Writes `model_v4_out.json`.
- `models/core.py`: pure probability arithmetic, unit-tested.
- `models/research_v4.py`: selection grids, metrics, verdicts. Audits the frozen constants.
- `models/archive/`: v1, v2, v3, v3.1, frozen as history.
- `scripts/pull_history.py`: schedules and team summaries from the NHL API, builds `data/games_all.csv`.
- `scripts/pull_asof_snapshots.py`: cumulative team summaries at weekly cutoffs, so save-percentage snapshots never peek at the game being priced.
- `scripts/pull_goalies_starter.py`: one boxscore per game into `data/boxscore_raw/`, extracts goalie lines.
- `scripts/build_team_sog.py`: builds `data/team_sog_all.csv` from those boxscores.
- `docs/refit-2026-12-09.md`: the day I found 39 opening games missing from training data, restored them, and refit.
- `docs/market-tests-2026-12-17.md`: shots-on-goal and first-period market tests.

Raw pulls and generated outputs are gitignored. The full local workspace is about 900 MB, most of it boxscores and experiment logs. None of that belongs in a repo. The pull scripts rebuild what the model needs from the NHL API, which needs no key.

## Usage

Pull data, then price a day. Fixtures are a JSON list of `{"away", "home", "utc", "id"}` objects. The date is the US game date.

```sh
.venv/bin/python scripts/pull_history.py
.venv/bin/python scripts/pull_asof_snapshots.py
.venv/bin/python scripts/pull_goalies_starter.py
.venv/bin/python scripts/build_team_sog.py
.venv/bin/python models/model_v4.py --date 2026-12-18 --fixtures fixtures.json
```

Output lands in `model_v4_out.json`: per-game probabilities, markets, recommendations, ratings, and the calibration state. Missing inputs stop the run with a named error. A fixture team absent from the snapshot or club file is a data problem, and the model says so instead of substituting a neutral number.

Two honest warnings. First, `club_stats_raw.json` in the repo root still comes from a manual NHL API pull; no script here refreshes it yet. Second, the archived versions in `models/archive/` are a record, not entry points. They resolve paths relative to their original location and are excluded from lint on purpose.

If the NHL API refuses direct requests from your network, set `HTTPS_PROXY` and the pull scripts will use it.

## Tests

```sh
.venv/bin/python -m unittest discover -s tests
```

Unit tests cover the pure pricing core in `models/core.py`. Smoke tests check that scripts parse, frozen constants match this README, and no personal paths creep back in. For behaviour proof after a refactor, `.cursor/skills/verify-nhl-prediction/` holds a golden-output check: run v4 on a frozen data snapshot and compare the output JSON key by key. That check is how the research/production split was verified to leave every probability unchanged.

## What I rejected

The experiment log behind this model runs to hundreds of cycles. Most ideas died. Starter-versus-backup identity, referee effects, per-team first-period goal share, and goalie hot-hand features all failed their gates and stayed out. An expected-goals model built from 240,685 shots improved shot valuation but did not improve game prediction, so it does not feed v4. Keeping the rejects out is most of the work.

## Author

**Arif Wicaksono Komarudin**

- GitHub: [@xline8](https://github.com/xline8)
- LinkedIn: [arif-wicaksono-komarudin](https://linkedin.com/in/arif-wicaksono-komarudin-897355213)

## Contributing

Issues and pull requests are welcome. If you change model code, include the golden-output check result. Probabilities that move without a stated reason will not be merged.

## License

MIT. See [LICENSE](LICENSE).
