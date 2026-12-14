#!/usr/bin/env python
"""Run the full experiment suite and write every artifact.

Usage:
    python scripts/run_all.py               # defaults: 600 s paths, 3 seeds
    python scripts/run_all.py --duration 900 --seeds 20240102 20240103 20240104 20240105
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mmlab.experiments.runner import run_all  # noqa: E402
from mmlab.config import ROOT as CFG_ROOT  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--seeds", type=int, nargs="+",
                    default=[20240102, 20240103, 20240104])
    ap.add_argument("--paths", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    latest = run_all(mm_duration=args.duration, seeds=args.seeds, n_paths=args.paths)
    elapsed = time.time() - t0

    print(f"Experiment suite finished in {elapsed:.1f}s")
    print(f"  runs:            {latest['market_making']['n_runs']}")
    print(f"  best average:    {latest['market_making']['best_strategy']}")
    print(f"  best worst-case: {latest['market_making'].get('best_by_worst_regime')}")
    print(f"  execution:       {latest['execution']['best_policy_by_mean_is']}")
    print(f"  stress verdict:  {latest['stress']['verdict']}")
    print(f"  artifacts:       {CFG_ROOT / 'results'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
