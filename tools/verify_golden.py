#!/usr/bin/env python3
"""Golden-output verification for model v4.

Copies this repo to a temp dir, drops in a frozen input snapshot, runs
models/model_v4.py, and compares model_v4_out.json against an expected
output file key by key. Exit 0 means every shared key matches
(floats within 1e-9, for numpy/scipy version noise).

Usage:
  python tools/verify_golden.py \
      --snapshot <dir with data/ + fixtures.json + club_stats_raw.json> \
      --expected <path to expected model_v4_out.json>
"""

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def close(a, b, tol=1e-9):
    """Structural equality with float tolerance.

    Exact equality breaks across numpy/scipy versions at the last
    digit; a real behaviour change moves probabilities far past tol.
    """
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b, strict=True))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--date", help="US game date passed to the model")
    args = ap.parse_args()
    snap = pathlib.Path(args.snapshot)
    expected = json.loads(pathlib.Path(args.expected).read_text())

    with tempfile.TemporaryDirectory() as tmp:
        work = pathlib.Path(tmp) / "repo"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "data", "__pycache__"))
        shutil.copytree(snap / "data", work / "data")
        shutil.copy(snap / "club_stats_raw.json", work / "club_stats_raw.json")
        cmd = [sys.executable, "models/model_v4.py", "--fixtures", str(snap / "fixtures.json")]
        if args.date:
            cmd += ["--date", args.date]
        run = subprocess.run(
            cmd,
            cwd=work,
            capture_output=True,
            text=True,
        )
        if run.returncode != 0:
            print(run.stdout[-2000:])
            print(run.stderr[-2000:], file=sys.stderr)
            return 1
        got = json.loads((work / "model_v4_out.json").read_text())

    diffs = [k for k in sorted(set(got) & set(expected)) if not close(got[k], expected[k])]
    only_new = sorted(set(got) - set(expected))
    only_old = sorted(set(expected) - set(got))
    for k in sorted(set(got) & set(expected)):
        print(k, "DIFF" if k in diffs else "SAME")
    if only_new:
        print("keys only in new output:", only_new)
    if only_old:
        print("keys only in expected output:", only_old)
    if diffs:
        print("FAIL:", diffs)
        return 1
    print("PASS: all shared keys identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
