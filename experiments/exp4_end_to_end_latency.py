"""Experiment 4: End-to-end latency on variant-0 test queries (DATA_AND_SCHEMAS.md §5).

Supports --dry-run (prints execution count without running Spark).
Does NOT mock real Spark executions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from bd04.common import config

CSV_HEADER = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "rule", "K", "rep", "hw_id", "alloc_id", "dataset", "sf",
    "split_group", "query_uid", "chosen_plan_id", "default_plan_id", "run_idx",
    "latency_s", "selection_ms", "total_s", "default_median_s", "is_regression", "status",
]

METHOD_SPECS = [
    ("catalyst_aqe", "default", 0),
    ("li2024", "median", 0),
    ("ensemble_cqr", "upper", 0),
    ("zero_shot", "upper", 0),
    ("few_shot_affine", "upper", 10),
    ("few_shot_affine", "median", 10),
    ("few_shot_affine", "upper", 5),
    ("few_shot_affine", "upper", 20),
    ("target_only", "upper", -1),
    ("leap_style", "rank", 0),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 4: end-to-end latency")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--plans", type=Path, default=Path("data/processed/plans.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("data/processed/runs.parquet"))
    parser.add_argument("--hw", nargs="+", default=["source", "target"])
    parser.add_argument("--dry-run", action="store_true", help="Print planned execution count and exit")
    parser.add_argument("--out", type=Path, default=Path("results/csv/exp4_end_to_end_latency.csv"))
    args = parser.parse_args(argv)

    exp_cfg = config.load("configs/experiments.yaml")
    measured_runs = int(exp_cfg["measured_runs"])

    if not args.splits.exists():
        print(f"ERROR: splits file not found: {args.splits}")
        return 1

    splits = pd.read_csv(args.splits)
    # Variant-0 test queries (each query_uid is test in exactly one fold)
    v0_test = splits[(splits["role"] == "test") & (splits["query_uid"].str.endswith("-v0"))]["query_uid"].unique()
    n_queries = len(v0_test)
    n_hw = len(args.hw)
    n_methods = len(METHOD_SPECS)
    total_executions = n_queries * n_hw * n_methods * measured_runs

    print(f"Exp4 dry-run summary:")
    print(f"  variant-0 test queries: {n_queries}")
    print(f"  hardware profiles:      {args.hw} ({n_hw})")
    print(f"  method configurations:  {n_methods}")
    print(f"  measured runs/method:   {measured_runs}")
    print(f"  TOTAL executions:       {total_executions}")

    if args.dry_run:
        return 0

    for p in (args.plans, args.runs):
        if not p.exists():
            print(f"ERROR: Live Exp4 requires real collected {p} and a running Docker Spark cluster.")
            return 1

    print("ERROR: Live Exp4 execution requires a running Docker Spark cluster and trained Phase 2-4 checkpoints.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
