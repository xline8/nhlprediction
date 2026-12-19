# New NHL Market Tests: Shots (SOG) and Period 1 Goals
Test date: December 17, 2026. Production and the report are not changed; this is only a test report.

## How the test works (simple)
- Predictions were made only from data before the game (no peeking at the result).
- Main test period: the 2025/26 season + the start of 2026/27, n=1,628 games. The 2024/25 season was used as a comparison.
- "Promised vs actual": the average probability promised by the model compared with what actually happened. A small difference = honest.
- "Error score (log loss)": the smaller, the better. Compared with a naive guess (league average only, without looking at the teams).

## 1. Shots on goal (Shots On Goal): FIT TO PUBLISH
Estimated shots from each team's average over its last 10 games (attacking + the opponent's shots conceded), Over/Under probabilities from Poisson. Shots are counted in regulation time only (3 periods).

| Market | Promised Over | Actual Over | Difference | Chosen side: promised → hit | Model vs naive error score |
|---|---:|---:|---:|---|---|
| Total ≥ 52 shots (line 51.5) | 65.8% | 64.4% | -1.4 points | 66.8% → 65.2% | 0.641 vs 0.706 |
| Total ≥ 57 shots (line 56.5) | 40.4% | 38.9% | -1.5 points | 62.3% → 61.4% | 0.659 vs 0.720 |
| Per team ≥ 28 (line 27.5), with home/away correction | home 52.2% / away 45.3% | 50.0% / 42.9% | -2.2 / -2.4 points | ±60% → ±60-61% | 0.665 / 0.659 vs 0.726 / 0.715 |

- The comparison season 2024/25 gave results in the same direction (differences of -0.6 and -1.2 points).
- Verdict: **fit to add** to the report, both total and per team. The model is clearly smarter than a league-average guess, and its promise is off by only about 1-2 points (slightly too confident on Over, so the minimum price should be given a small cushion).
- Note: per team must use the home/away correction (the home team shoots more; without the correction the away team's promise is off by -6.8 points).
- Settlement note: this test uses regulation-time shots. It must be confirmed whether the bookmaker market counts overtime or not before it is made a pick.

## 2. Period 1 goals: NOT FIT as a pick
Probability from model v4 expected goals × frozen period 1 share of 29.5%, Poisson.

| Market | Promised Over | Actual Over | Difference | Model vs naive error score |
|---|---:|---:|---:|---|
| Total period 1 goals ≥ 2 (line 1.5) | 52.7% | 54.8% | +2.0 points | 0.688 vs 0.689 |
| Total period 1 goals ≥ 1 (line 0.5) | 82.9% | 82.7% | -0.1 points | 0.461 vs 0.460 |
| Home team scores in period 1 | 59.4% | 60.0% | +0.6 points | 0.669 vs 0.673 |
| Away team scores in period 1 | 57.7% | 58.9% | +1.2 points | 0.678 vs 0.678 |

- Its promise is honest (small difference), but the model can barely distinguish which games will be busy in period 1: its probabilities cluster at 48-55% for almost all games, and its error score is practically the same as a league-average guess.
- Verdict: **not fit to be a pick**. It may be shown as information only ("the probability of a period 1 goal is around 83%"), but do not make it a recommendation because there is no edge over an ordinary guess. The only slightly useful one: the home team scores in period 1, and even that is weak.

## Conclusion
1. Shots (SOG): add: total and per team (with home/away correction), a small cushion on the minimum price.
2. Period 1 goals: do not make it a pick; information only if desired.
