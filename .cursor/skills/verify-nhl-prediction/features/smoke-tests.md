# Smoke tests

## Sub-features

- Every script parses.
- Frozen constants in code match the README.
- No personal paths, no slip-repricing code, no em dashes.

## How to get to it (user POV)

`python -m unittest discover -s tests` from the repo root.

## Driving it with unittest

Same command. Seconds, no data needed, safe in CI.

## Gotchas

- These tests cannot import the model scripts (they execute on import).
  They check text and syntax only. Behavior proof is the golden run.
