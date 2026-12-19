<div id="top"></div>

<div align="center">

# 🏒 NHL Prediction

<p align="center">
  <em>Walk-forward NHL game pricing from the league's own data, validated on sealed seasons.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Model-v4%20Production-0EA5E9?style=flat-square" alt="Model v4 Production" />
  <img src="https://img.shields.io/badge/Data-Official%20NHL%20API-10B981?style=flat-square" alt="Official NHL API" />
  <img src="https://img.shields.io/badge/Tests-20%20Passing-0EA5E9?style=flat-square" alt="20 Tests Passing" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="#-overview">Overview</a> |
  <a href="#-results">Results</a> |
  <a href="#-how-v4-works">How v4 Works</a> |
  <a href="#-getting-started">Getting Started</a> |
  <a href="#-cli-usage">CLI Usage</a> |
  <a href="#-project-structure">Project Structure</a> |
  <a href="#-testing">Testing</a>
</p>

</div>

---

> Production NHL pricing model (v4) running daily since 13 November 2026. Poisson ratings, Elo blend, rolling calibration, and a trailing shots-on-goal layer. Every component was selected on development seasons and judged on sealed ones.

## 📍 Overview

Most sports models are tuned on the same games they are later judged on. This one is not. Constants were chosen on the 2023-24 and 2024-25 seasons with walk-forward fitting: every historical prediction uses only games played before its date. The 2025-26 season and the partial 2026-27 season stayed sealed until the adoption verdict.

The model prices moneyline, regulation outcomes, totals, team totals, BTTS, first-period goals, and shots-on-goal markets. Day to day it is used mostly for regulation team totals.

> [!IMPORTANT]
> Live results run about 1.6 points overconfident against promised probabilities (140 of 207 delivered picks hit through 18 December 2026, 67.6% against a promised average near 69.2%). Treat the probabilities as estimates with a known bias, not as guarantees.

---

## 📊 Results

Moneyline log loss, lower is better:

| Window | v3.1 | v4 |
| :--- | ---: | ---: |
| Combined test | 0.6821 | **0.6784** |
| Sealed 2025-26 season | 0.6875 | **0.6846** |

| Check | Result |
| :--- | :--- |
| **Live grading** | 140/207 team-total picks hit (67.6%) vs ~69.2% promised, through 18 December 2026 |
| **Known defect** | Picks at 70%+ confidence go wrong more often than under v3.1. Monitored, not patched with a factor fitted to the live sample |
| **Refactor proof** | Research/production split verified by golden-output comparison: every probability unchanged, runtime ~55s → ~13s |

---

## ⚙️ How v4 Works

| Layer | Details |
| :--- | :--- |
| **Poisson ratings** | Log-linear attack/defence ratings fitted per game date with time decay (half-life 56 days) and ridge shrinkage (kappa 15). Fitting the full schedule accounts for strength of schedule directly. |
| **Rest covariates** | Own back-to-back, opponent back-to-back, and rest difference capped at three days, fitted inside the rating model. |
| **Dixon-Coles** | Low-scoring draw correction, rho frozen at -0.15 from the development grid. |
| **OT/SO layer** | Empirical overtime/shootout probabilities fitted expanding from past tied games. Shootout home-win rate shrunk toward 50% with a Beta prior worth 200 games. |
| **Elo blend** | Log-space blend with Elo (K=8, home advantage 40), weight 0.55 on the model. |
| **SOG layer (v4)** | Logistic adjustment on trailing-10 shots-on-goal differentials. Defensive feature carries about twice the weight of the offensive one. Fitted on development seasons, then frozen. |
| **Rolling calibration** | Temperature scaling (moneyline) and Platt scaling (regulation), fitted only on past predictions from the same stream. |
| **Goalie adjustment** | Save percentage regressed toward the league mean before adjusting defence. Starter/backup mixture for the day's games, capped at ±4 points of win probability. Backup-starter totals are priced as a separate scenario, never in the headline. |

First-period goals use a frozen 29.5% share of expected goals. A market test on 17 December 2026 found that accurate but useless for picking, so it stays information only. Total and per-team shots-on-goal markets passed the same test. See [docs/market-tests-2026-12-17.md](docs/market-tests-2026-12-17.md).

Constants selected on the development window are frozen in `models/model_v4.py`. The grids that selected them live in `models/research_v4.py` and can re-derive them on demand. Calibration, the OT layer, Elo ratings, and the final fit are rolling quantities and update as games accumulate.

---

## 🚀 Getting Started

### Prerequisites

| Requirement | Notes |
| :--- | :--- |
| **Python** | 3.11 or newer |
| **API key** | None. Data comes from the official NHL API |
| **Network** | Direct NHL API access, or set `HTTPS_PROXY` |

### Install

```sh
git clone https://github.com/xline8/nhlprediction.git
cd nhlprediction
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Pull data and price a day

```sh
.venv/bin/python nhl.py update
.venv/bin/python models/model_v4.py --date 2026-12-18 --fixtures fixtures.json
```

`nhl.py update` runs the four data scripts under `scripts/` and pulls goalie stats into `club_stats_raw.json`.

Fixtures are a JSON list of `{"away", "home", "utc", "id"}` objects. The date is the US game date. Output is `model_v4_out.json`: per-game probabilities, markets, recommendations, ratings, and calibration state.

Missing inputs stop the run with an error naming the file or team. The model does not substitute neutral values for missing snapshot or club data.

---

## 💻 CLI Usage

There is an interactive menu. One command, then pick a number:

```sh
python nhl.py
```

```text
  1. Predict today's games
  2. Predict tomorrow's games
  3. Predict another date
  4. Update data
  5. Show last results
  0. Exit
```

The menu downloads data when needed, pulls the schedule and goalie stats from the NHL API, runs the model, and prints picks sorted by probability with kickoff times in WIB and minimum odds. Direct commands work too: `python nhl.py today`, `tomorrow`, `date 2026-12-20`, `update`, `results`.

For scripts and automation:

```sh
# Price a day (fixtures file + US game date)
.venv/bin/python models/model_v4.py --date 2026-12-18 --fixtures fixtures.json

# Custom data/output locations
.venv/bin/python models/model_v4.py --date 2026-12-18 --fixtures fixtures.json \
  --data-dir data --club-stats club_stats_raw.json --output model_v4_out.json

# Re-derive and audit the frozen constants (grids, metrics, verdicts).
# Needs the same data files plus a model_v2_out.json fixture snapshot
# from the archived v2, matching its hardcoded reference date.
.venv/bin/python models/research_v4.py
```

<details>
<summary><strong>Data scripts</strong></summary>

| Script | Description |
| :--- | :--- |
| `scripts/pull_history.py` | Schedules and team summaries from the NHL API, builds `data/games_all.csv`. |
| `scripts/pull_asof_snapshots.py` | Cumulative team summaries at weekly cutoffs, so save-percentage snapshots never peek at the game being priced. |
| `scripts/pull_goalies_starter.py` | One boxscore per game into `data/boxscore_raw/`, extracts goalie lines. |
| `scripts/build_team_sog.py` | Builds `data/team_sog_all.csv` from boxscores. Run before the model when new boxscores land. |

</details>

---

## 📁 Project Structure

```text
nhlprediction/
├── models/
│   ├── model_v4.py      # Production pricer, frozen constants
│   ├── core.py          # Pure probability arithmetic, unit-tested
│   ├── research_v4.py   # Selection grids, metrics, adoption verdicts
│   └── archive/         # v1, v2, v3, v3.1 frozen as history
├── scripts/             # NHL API pulls and data builders
├── tools/
│   └── verify_golden.py # Golden-output refactor check
├── tests/               # 20 unit and smoke tests
├── docs/
│   ├── refit-2026-12-09.md        # 39 missing opening games, found and restored
│   └── market-tests-2026-12-17.md # SOG and first-period market tests
├── nhl.py               # Interactive menu CLI
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

Raw pulls and generated outputs are gitignored. The local workspace is about 900 MB, mostly boxscores and experiment logs. The pull scripts rebuild what the model needs.

---

## 🧪 Testing

```sh
.venv/bin/python -m unittest discover -s tests
```

20 tests cover the pricing core, the menu CLI helpers, and repo smoke checks. For refactor proof, `tools/verify_golden.py` runs v4 on a frozen data snapshot and compares the output JSON against a saved expected file, key by key.

---

## ⚠️ Limitations

`club_stats_raw.json` is refreshed by the menu CLI (`python nhl.py update` or any prediction run). Running `models/model_v4.py` directly requires that file to exist already. Archived versions in `models/archive/` are a record, not entry points. Live probabilities run about 1.6 points overconfident, and the 70%+ confidence defect is open. Ideas that failed their tests stay out: starter-versus-backup identity, referee effects, per-team first-period goal share, goalie hot-hand features, and an expected-goals model built from 240,685 shots that improved shot valuation but not game prediction.

---

## Contributing

Changes are expected to arrive with tests, or a golden-output check when model behaviour is touched, documentation updated in the same commit, and green CI. Structural changes should be discussed in an issue before implementation.

---

## 📝 License

Released under the [MIT License](LICENSE).

---

<div align="center">
  <sub>Not affiliated with the NHL or any team.</sub>
  <br /><br />
  <a href="#top"><strong>Back to Top</strong></a>
</div>

