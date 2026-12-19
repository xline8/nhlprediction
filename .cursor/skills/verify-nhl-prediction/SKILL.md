---
name: verify-nhl-prediction
description: Verify the NHL prediction model in this repo by golden-output comparison. Use before and after any refactor of models/ or scripts/ to prove behavior did not change.
---

# Verify nhl-prediction

The surface is a CLI pipeline, not an app. The model scripts run top to
bottom on import, so there is no importable interface to unit test. Proof
means: run model v4 on a frozen input snapshot and show the output JSON is
identical to the expected output, key by key.

## Launch

No server. One-time setup:

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

A verification run takes about one minute (walk-forward grids).

## Doctor

```sh
python -m unittest discover -s tests   # parse + frozen constants, seconds
ruff check models scripts tests
```

If either fails, fix that first. A golden run on a broken base proves
nothing.

## Drive

You need a frozen snapshot directory containing:

- `data/games_all.csv`
- `data/team_sog_all.csv`
- `data/team_summary_asof_all.json`
- `fixtures.json` (list of away/home/utc/id)
- `club_stats_raw.json`

plus the expected `model_v4_out.json` produced from that same snapshot.
Snapshots live outside the repo (raw data is gitignored on purpose).

```sh
python .cursor/skills/verify-nhl-prediction/verify_golden.py \
    --snapshot <snapshot-dir> \
    --expected <expected-model_v4_out.json> --date <us-game-date>
```

The helper copies the repo to a temp dir, so the working tree and any
local `data/` are never touched. Two runs can go side by side.

## Evidence

- Exit code 0 and `PASS: all shared keys identical`.
- The per-key SAME/DIFF list. A DIFF on `metrics`, `today`, or
  `ratings_final` after a refactor means behavior changed: stop and
  explain it before going further.
- Key-set differences are reported separately. Removing a key on purpose
  (for example the old slip-repricing keys) shows as "only in expected"
  and is not a failure, but it must be a deliberate, stated change.

## Cleanup

The helper cleans its own temp dir. Nothing else is started, so nothing
else needs teardown. Keep the snapshot and expected output: they are the
evidence.

## Helpers

- `verify_golden.py` in this folder, invocation shown above.
