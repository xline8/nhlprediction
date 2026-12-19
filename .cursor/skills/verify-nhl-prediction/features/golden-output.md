# Golden output

## Sub-features

- Full v4 run on frozen inputs.
- Key-by-key comparison against expected output.

## How to get to it (user POV)

Run the helper from the repo root with a snapshot and expected output.

## Driving it with the helper

```sh
python .cursor/skills/verify-nhl-prediction/verify_golden.py \
    --snapshot <snapshot-dir> --expected <expected.json>
```

## Gotchas

- `models/model_v2.py` has hardcoded TARGETS and `model_v4.py` a hardcoded
  REF_ORD. A snapshot from a different date than REF_ORD still runs, but
  the `today` section then prices that date's fixtures. Compare like with
  like.
- The run takes about one minute. That is the walk-forward grid, not a hang.
