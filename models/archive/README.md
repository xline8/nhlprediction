# Archived model versions

Frozen history. Do not edit, do not lint, do not reformat.

- `model_run.py`: v1, first one-night model.
- `model_v3.py`: v3, walk-forward verdict frozen 13 November 2026.
- `model_v3_1.py`: v3.1, superseded by v4 on 13 November 2026.

v2 still lives in `models/` because v4 reads its fixture list. It joins
this archive once the fixtures seam lands. Production is
`models/model_v4.py`; research grids live in `models/research_v4.py`.

Note: archived scripts resolve paths relative to their original location
in `models/`. They are kept as a record, not as runnable entry points.
