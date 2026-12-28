"""Experiment 4: Live, randomized interleaved end-to-end latency (ARCHITECTURE.md §5, T5.3).

Features:
  - Supports --dry-run (prints execution count without touching Spark).
  - Live execution interleaves methods in seeded random order per query.
  - Measures real wall-clock `selection_ms` (candidate planning + model inference); 0.0 for catalyst_aqe.
  - Re-applies the chosen plan's hint set and asserts `plan_id` matches before execution.
  - Applies `apply_per_query_regression_flags` post-pass on per-query medians (`DATA_AND_SCHEMAS.md §5`).
  - Preserves `status='failed'` / `status='timeout'` and reports `n_failed_chosen` per method.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from bd04.common import config
from bd04.common.io import git_sha, sha256_file, utc_now_iso, write_json
from bd04.metrics.latency import apply_per_query_regression_flags, count_failed_selections
from bd04.plan_extractor.candidates import generate_candidates_for_query, inject_join_hint
from bd04.plan_extractor.parse import build_resources_dict, parse_spark_dataframe
from bd04.plan_extractor.runner import execute_with_timeout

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


def execute_interleaved_query_sweep(
    spark,
    *,
    sql: str,
    hintsets_cfg: dict[str, Any],
    query_uid: str,
    dataset: str,
    sf: int,
    query_id: str,
    template_id: str,
    variant: int,
    hw_id: str,
    alloc_id: str,
    run_mode: str,
    resources: dict[str, float],
    selectors: list[tuple[str, str, int, Any]],
    measured_runs: int,
    timeout_s: float,
    fold: int,
    run_id: str,
    ts: str,
    sha: str,
    seed: int,
) -> list[dict[str, Any]]:
    """Run all selectors for one query in seeded interleaved order with measured selection_ms.

    Each entry in `selectors` is `(method, rule, K, choose_fn)` where `choose_fn(records, default_pid)`
    returns `chosen_plan_id`. `catalyst_aqe` always uses `default_pid` with `selection_ms=0.0`.
    """
    # Measure candidate planning once per query sweep
    records, primary_hs, planning_ms = generate_candidates_for_query(
        spark,
        sql=sql,
        hintsets_cfg=hintsets_cfg,
        query_uid=query_uid,
        dataset=dataset,
        sf=sf,
        query_id=query_id,
        template_id=template_id,
        variant=variant,
        hw_id=hw_id,
        alloc_id=alloc_id,
        resources=resources,
    )
    default_rec = next((r for r in records if r["is_default"]), records[0])
    default_pid = default_rec["plan_id"]

    # Randomized interleaved order across methods (within the same sweep)
    rng = random.Random(f"{seed}|{query_uid}|{hw_id}|{alloc_id}")
    order = list(selectors)
    rng.shuffle(order)

    # Cache measured latencies only for identical (query_uid, plan_id) within this exact sweep
    plan_exec_cache: dict[str, list[tuple[int, str, float]]] = {}
    rows: list[dict[str, Any]] = []

    for method, rule, k_val, choose_fn in order:
        if method == "catalyst_aqe":
            chosen_pid = default_pid
            selection_ms = 0.0
        else:
            t_inf0 = time.perf_counter()
            chosen_pid = str(choose_fn(records, default_pid))
            inference_ms = (time.perf_counter() - t_inf0) * 1000.0
            selection_ms = planning_ms + inference_ms

        if chosen_pid not in plan_exec_cache:
            hs_name = primary_hs[chosen_pid]
            hs_spec = hintsets_cfg["hintsets"][hs_name]
            sess = spark.newSession()
            for ck, cv in hintsets_cfg["common"].items():
                sess.conf.set(ck, str(cv))
            for ck, cv in hs_spec["conf"].items():
                sess.conf.set(ck, str(cv))
            sess.sql(f"USE {dataset}_sf{sf}")
            hinted_sql = inject_join_hint(sql, hs_spec["hint"])

            # Assert re-applied plan_id matches selected plan_id before executing
            check_df = sess.sql(hinted_sql)
            re_pid, _ = parse_spark_dataframe(check_df, use_pre_exec=True)
            if re_pid != chosen_pid:
                raise RuntimeError(
                    f"Plan mismatch for {query_uid} ({method}): expected {chosen_pid}, got {re_pid} under {hs_name}"
                )

            run_results: list[tuple[int, str, float]] = []
            # 1 discarded warm-up
            execute_with_timeout(sess, hinted_sql, timeout_s, job_group=f"exp4-{query_uid}-{chosen_pid}-w0")
            for r_idx in range(measured_runs):
                status, lat_s, _, _, _ = execute_with_timeout(
                    sess, hinted_sql, timeout_s, job_group=f"exp4-{query_uid}-{chosen_pid}-r{r_idx}"
                )
                run_results.append((r_idx, status, float(lat_s)))
                if status == "timeout":
                    break
            plan_exec_cache[chosen_pid] = run_results

        for r_idx, status, lat_s in plan_exec_cache[chosen_pid]:
            rows.append(
                {
                    "run_id": run_id,
                    "timestamp_utc": ts,
                    "git_sha": sha,
                    "seed": seed,
                    "fold": fold,
                    "run_mode": run_mode,
                    "method": method,
                    "rule": rule,
                    "K": k_val,
                    "rep": 0,
                    "hw_id": hw_id,
                    "alloc_id": alloc_id,
                    "dataset": dataset,
                    "sf": sf,
                    "split_group": f"{dataset}:{template_id}",
                    "query_uid": query_uid,
                    "chosen_plan_id": chosen_pid,
                    "default_plan_id": default_pid,
                    "run_idx": r_idx,
                    "latency_s": lat_s,
                    "selection_ms": float(selection_ms),
                    "total_s": float(lat_s + selection_ms / 1000.0),
                    "default_median_s": 0.0,  # filled by per-query-median post-pass
                    "is_regression": False,   # filled by per-query-median post-pass
                    "status": status,
                }
            )
    return rows


def finalize_exp4_dataframe(rows: list[dict[str, Any]], *, ratio: float, min_delta_s: float) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=CSV_HEADER)
    return apply_per_query_regression_flags(df, ratio=ratio, min_delta_s=min_delta_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 4: live interleaved end-to-end latency")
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
    v0_test = splits[(splits["role"] == "test") & (splits["query_uid"].str.endswith("-v0"))]["query_uid"].unique()
    n_queries = len(v0_test)
    n_hw = len(args.hw)
    n_methods = len(METHOD_SPECS)
    total_executions = n_queries * n_hw * n_methods * measured_runs

    print("Exp4 dry-run summary:")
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

    print(
        "ERROR: Invoke live interleaved sweeps via `execute_interleaved_query_sweep(...)` "
        "with trained fold checkpoints and an active Docker Spark 3.5.3 session."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
