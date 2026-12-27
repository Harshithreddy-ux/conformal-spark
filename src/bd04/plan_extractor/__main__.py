"""CLI entry point for bd04.plan_extractor (ARCHITECTURE.md §1.3, T1.5-T1.7)."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import pandas as pd

from bd04.common import config
from bd04.common.ids import make_query_uid, parse_template_id
from bd04.common.io import append_jsonl, read_json
from bd04.common.spark_session import create_spark_session
from bd04.plan_extractor.candidates import generate_candidates_for_query
from bd04.plan_extractor.parse import build_resources_dict
from bd04.plan_extractor.runner import append_runs_parquet, load_existing_run_keys, run_candidate_plan

PLANS_PATH = Path("data/processed/plans.jsonl")
RUNS_PATH = Path("data/processed/runs.parquet")
SPLITS_PATH = Path("data/processed/splits.csv")


def run_audit(splits_path: Path = SPLITS_PATH, runs_path: Path = RUNS_PATH) -> int:
    if not splits_path.exists():
        print(f"ERROR: splits file not found: {splits_path}")
        return 1
    if not runs_path.exists():
        print(f"ERROR: runs file not found: {runs_path}")
        return 1
    runs = pd.read_parquet(runs_path)
    have_source = set(runs.loc[runs["hw_id"] == "source", "query_uid"].unique())
    have_target = set(runs.loc[runs["hw_id"] == "target", "query_uid"].unique())

    missing_source: set[str] = set()
    missing_target: set[str] = set()
    with open(splits_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q_uid = row["query_uid"]
            role = row["role"]
            if role in {"train", "val", "test"} and q_uid not in have_source:
                missing_source.add(q_uid)
            if role in {"calib_pool", "test", "train", "val"} and q_uid not in have_target:
                missing_target.add(q_uid)

    print(f"Total runs: {len(runs)} (unique run_keys: {runs['run_key'].nunique()})")
    print(f"Queries missing on source: {len(missing_source)}")
    print(f"Queries missing on target: {len(missing_target)}")
    if have_source and have_target:
        common = have_source & have_target
        if common:
            src_med = runs[(runs["hw_id"] == "source") & (runs["query_uid"].isin(common))]["latency_s"].median()
            tgt_med = runs[(runs["hw_id"] == "target") & (runs["query_uid"].isin(common))]["latency_s"].median()
            ratio = (tgt_med / src_med) if src_med > 0 else float("inf")
            print(f"Common-query median latency: source={src_med:.3f}s, target={tgt_med:.3f}s, ratio={ratio:.2f}x")
    return 0 if (not missing_source and not missing_target) else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BD-04 Catalyst plan extractor and runner")
    parser.add_argument("--dataset", choices=["tpch", "tpcds", "job"])
    parser.add_argument("--sf", type=int)
    parser.add_argument("--hw", help="Path to configs/hw_*.yaml")
    parser.add_argument("--alloc", help="Allocation ID (e.g. S1, T1)")
    parser.add_argument("--queries", help="Comma-separated query IDs (e.g. q1,q3)")
    parser.add_argument("--variant", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Extract plans without executing")
    parser.add_argument("--audit", action="store_true", help="Audit collected runs against splits.csv")
    parser.add_argument("--plans-out", type=Path, default=PLANS_PATH)
    parser.add_argument("--runs-out", type=Path, default=RUNS_PATH)
    args = parser.parse_args(argv)

    if args.audit:
        return run_audit(runs_path=args.runs_out)

    if not args.dataset or not args.sf or not args.hw:
        parser.error("--dataset, --sf, and --hw are required unless --audit is specified")

    hw_cfg = config.load(args.hw, kind="hw")
    alloc_id = args.alloc or hw_cfg["primary_alloc"]
    hintsets_cfg = config.load("configs/hintsets.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    wl_cfg = config.load("configs/workloads.yaml")
    timeout_s = args.timeout_s if args.timeout_s is not None else float(exp_cfg["timeout_s"])

    measured_path = Path(f"data/processed/hw_measured_{hw_cfg['hw_id']}.json")
    measured_hw = read_json(measured_path) if measured_path.exists() else None
    resources = build_resources_dict(hw_cfg, alloc_id, measured_hw=measured_hw)

    qdir = Path(wl_cfg["datasets"][args.dataset]["query_dir"])
    if args.queries:
        target_qids = [q.strip() for q in args.queries.split(",") if q.strip()]
        sql_files = [qdir / f"{q}-v{args.variant}.sql" for q in target_qids]
    else:
        sql_files = sorted(qdir.glob(f"*-v{args.variant}.sql"))

    spark = create_spark_session(hw_cfg, alloc_id, app_name="bd04-extract")
    existing_keys = load_existing_run_keys(args.runs_out)
    rng = random.Random(exp_cfg["seed"])

    try:
        for sql_file in sql_files:
            if not sql_file.exists():
                print(f"WARNING: missing SQL file {sql_file}, skipping")
                continue
            stem = sql_file.stem
            query_id, v_part = stem.rsplit("-v", 1)
            variant = int(v_part)
            template_id = parse_template_id(args.dataset, query_id)
            query_uid = make_query_uid(args.dataset, args.sf, query_id, variant)
            sql = sql_file.read_text(encoding="utf-8")

            records, primary_hs, plan_ms = generate_candidates_for_query(
                spark,
                sql=sql,
                hintsets_cfg=hintsets_cfg,
                query_uid=query_uid,
                dataset=args.dataset,
                sf=args.sf,
                query_id=query_id,
                template_id=template_id,
                variant=variant,
                hw_id=hw_cfg["hw_id"],
                alloc_id=alloc_id,
                resources=resources,
            )
            append_jsonl(args.plans_out, records)
            print(f"{query_uid}: {len(records)} distinct candidate plan(s) ({plan_ms:.1f} ms planning)")

            if args.dry_run:
                continue

            rng.shuffle(records)
            for rec in records:
                pid = rec["plan_id"]
                rows = run_candidate_plan(
                    spark,
                    sql=sql,
                    hintsets_cfg=hintsets_cfg,
                    hintset_name=primary_hs[pid],
                    query_uid=query_uid,
                    dataset=args.dataset,
                    sf=args.sf,
                    plan_id=pid,
                    hw_id=hw_cfg["hw_id"],
                    alloc_id=alloc_id,
                    run_mode=hw_cfg["run_mode"],
                    warmup_runs=exp_cfg["warmup_runs"],
                    measured_runs=exp_cfg["measured_runs"],
                    timeout_s=timeout_s,
                    existing_keys=existing_keys,
                )
                added = append_runs_parquet(args.runs_out, rows)
                if added:
                    print(f"  {query_uid} / {pid}: appended {added} run(s)")
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
