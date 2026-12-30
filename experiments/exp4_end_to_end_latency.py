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

import numpy as np
import pandas as pd

from bd04.common import config
from bd04.common.ids import parse_template_id
from bd04.common.io import git_sha, read_json, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.metrics.latency import apply_per_query_regression_flags, count_failed_selections
from bd04.plan_extractor.candidates import generate_candidates_for_query, inject_join_hint
from bd04.plan_extractor.labels import aggregate_plan_labels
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
    cache_within_sweep: bool = True,
) -> list[dict[str, Any]]:
    """Run all selectors for one query in seeded interleaved order with measured selection_ms.

    Each entry in `selectors` is `(method, rule, K, choose_fn)` where `choose_fn(records, default_pid)`
    returns `chosen_plan_id`. `catalyst_aqe` always uses `default_pid` with `selection_ms=0.0`.
    Set `cache_within_sweep=False` (`--no-cache`) to execute every selector independently even
    when two methods select the same `plan_id`.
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

    # Optionally cache measured latencies only for identical (query_uid, plan_id) within this exact sweep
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

        if (not cache_within_sweep) or (chosen_pid not in plan_exec_cache):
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
            re_pid, _ = parse_spark_dataframe(check_df, use_pre_exec=True, extract_stats=False)
            if re_pid != chosen_pid:
                raise RuntimeError(
                    f"Plan mismatch for {query_uid} ({method}): expected {chosen_pid}, got {re_pid} under {hs_name}"
                )

            run_results: list[tuple[int, str, float]] = []
            # 1 discarded warm-up
            execute_with_timeout(sess, hinted_sql, timeout_s, job_group=f"exp4-{query_uid}-{method}-{chosen_pid}-w0")
            for r_idx in range(measured_runs):
                status, lat_s, _, _, _ = execute_with_timeout(
                    sess, hinted_sql, timeout_s, job_group=f"exp4-{query_uid}-{method}-{chosen_pid}-r{r_idx}"
                )
                run_results.append((r_idx, status, float(lat_s)))
                if status == "timeout":
                    break
            if cache_within_sweep:
                plan_exec_cache[chosen_pid] = run_results
        else:
            run_results = plan_exec_cache[chosen_pid]

        for r_idx, status, lat_s in run_results:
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


def load_fold_selectors(
    fold: int,
    *,
    models_dir: Path,
    feat_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    splits_df: pd.DataFrame,
    plans_index: dict[tuple[str, str, str, str], dict[str, Any]] | None = None,
    labels_df: pd.DataFrame | None = None,
    hw_id: str = "target",
    fit_calibrators: bool = False,
    allow_partial_methods: bool = False,
) -> list[tuple[str, str, int, Any]]:
    """Load trained fold artifacts and build `(method, rule, K, choose_fn)` selector list."""
    import torch
    from gensim.models import Word2Vec

    from bd04.base_model.data_stats import load_data_ae
    from bd04.base_model.features import collate_plans, encode_plan
    from bd04.base_model.train import build_base_model
    from bd04.few_shot_adapter.adapter import adapt_few_shot_affine, apply_affine_transform, assert_calib_only
    from bd04.leap_comparator.train import build_leap_model
    from bd04.risk_averse_selector.selector import select_plan
    from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset
    from bd04.uncertainty_model.train import build_quantile_model, predict_ensemble

    fold_dir = models_dir / f"fold{fold}"
    base_dirs = sorted((fold_dir / "li2024").glob("seed*"))
    if not base_dirs:
        raise FileNotFoundError(f"Missing li2024 checkpoint under {fold_dir / 'li2024'}")
    base_dir = base_dirs[0]

    w2v_dim = int(model_cfg["word2vec"]["dim"])
    ae_dims = tuple(int(d) for d in model_cfg["data_ae"]["dims"])
    w2v = Word2Vec.load(str(base_dir / "w2v.model"))
    _, tbl_emb = load_data_ae(base_dir / "data_ae.pt", dims=ae_dims)

    base_model = build_base_model(feat_cfg, model_cfg)
    base_model.load_state_dict(torch.load(base_dir / "model.pt", map_location="cpu", weights_only=False))
    base_model.eval()

    def _encode_batch(records: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return collate_plans([encode_plan(r, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for r in records])

    def _choose_base(records: list[dict[str, Any]], default_pid: str) -> str:
        with torch.no_grad():
            preds = np.exp(np.clip(base_model(**_encode_batch(records)).cpu().numpy(), -10.0, 12.0))
        cands = [{"plan_id": r["plan_id"], "lower_s": float(p), "median_s": float(p), "upper_s": float(p)} for r, p in zip(records, preds)]
        return str(select_plan(cands, query_uid=records[0]["query_uid"], default_plan_id=default_pid, rule="median")["chosen_plan_id"])

    selectors: list[tuple[str, str, int, Any]] = [
        ("catalyst_aqe", "default", 0, lambda _r, d: d),
        ("li2024", "median", 0, _choose_base),
    ]

    ens_dirs = sorted((fold_dir / "ensemble").glob("seed*"))
    if ens_dirs:
        ens_members = []
        for ed in ens_dirs:
            m = build_quantile_model(feat_cfg, model_cfg)
            m.load_state_dict(torch.load(ed / "model.pt", map_location="cpu", weights_only=False))
            m.eval()
            ens_members.append(m)

        cal_path = fold_dir / "calibrators.json"
        cal_data: dict[str, Any] = read_json(cal_path) if cal_path.exists() else {}
        qhat_src = cal_data.get("qhat_src")
        aff_params = cal_data.get("affine")

        if (qhat_src is None or (hw_id == "target" and aff_params is None)) and fit_calibrators:
            if plans_index is None or labels_df is None:
                raise ValueError("--fit-calibrators requires plans.jsonl and runs.parquet")
            f_sp = splits_df[splits_df["fold"] == fold]
            val_q = set(f_sp[f_sp["role"] == "val"]["query_uid"])
            cal_q = set(f_sp[f_sp["role"] == "calib_pool"]["query_uid"])
            target_cov = float(model_cfg["ensemble"]["coverage"])
            aff_cfg = model_cfg["affine"]

            def _gather_calib(qset: set[str], target_hw: str):
                ps, ys = [], []
                sub = labels_df[(labels_df["query_uid"].isin(qset)) & (labels_df["hw_id"] == target_hw) & (labels_df["calib_eligible"])]
                for _, row in sub.iterrows():
                    key = (row["query_uid"], row["plan_id"], row["hw_id"], row["alloc_id"])
                    if key in plans_index:
                        ps.append(plans_index[key])
                        ys.append(float(row["actual_s"]))
                return ps, np.asarray(ys, dtype=np.float64)

            if qhat_src is None:
                va_ps, va_ys = _gather_calib(val_q, "source")
                if not va_ps:
                    raise RuntimeError(f"Fold {fold}: no source val rows available to fit qhat_src")
                vq05, _, vq95, _ = predict_ensemble(ens_members, _encode_batch(va_ps))
                qhat_src, _ = fit_cqr_offset(np.log(np.maximum(va_ys, 0.001)), vq05, vq95, coverage=target_cov)
                qhat_src = float(qhat_src)

            if hw_id == "target" and aff_params is None:
                cp_ps, cp_ys = _gather_calib(cal_q, "target")
                if not cp_ps:
                    raise RuntimeError(f"Fold {fold}: no target calib_pool rows available to fit affine adapter")
                c_uids = [p["query_uid"] for p in cp_ps]
                assert_calib_only(c_uids, cal_q)
                cq05, cq50, cq95, _ = predict_ensemble(ens_members, _encode_batch(cp_ps))
                aff = adapt_few_shot_affine(
                    cq05, cq50, cq95, np.log(np.maximum(cp_ys, 0.001)), c_uids, float(qhat_src),
                    lambda_a=float(aff_cfg["lambda_a"]), lambda_b=float(aff_cfg["lambda_b"]), coverage=target_cov,
                )
                aff_params = {"a": float(aff["a"]), "b": float(aff["b"]), "qhat": float(aff["qhat"])}

        if qhat_src is None:
            if not allow_partial_methods:
                raise RuntimeError(f"Fold {fold}: missing calibrators.json (qhat_src); pass --fit-calibrators or --allow-partial-methods")
        else:
            qf = float(qhat_src)

            def _choose_ens(records: list[dict[str, Any]], default_pid: str, rule: str = "upper") -> str:
                q05, q50, q95, _ = predict_ensemble(ens_members, _encode_batch(records))
                lo, med, hi = apply_cqr_intervals(q05, q50, q95, qf)
                cands = [{"plan_id": r["plan_id"], "lower_s": float(l), "median_s": float(m), "upper_s": float(h)} for r, l, m, h in zip(records, lo, med, hi)]
                return str(select_plan(cands, query_uid=records[0]["query_uid"], default_plan_id=default_pid, rule=rule)["chosen_plan_id"])

            selectors.append(("ensemble_cqr", "upper", 0, lambda r, d: _choose_ens(r, d, "upper")))
            if hw_id == "target":
                selectors.append(("zero_shot", "upper", 0, lambda r, d: _choose_ens(r, d, "upper")))
                if aff_params is not None:
                    aa, ab, aq = float(aff_params["a"]), float(aff_params["b"]), float(aff_params["qhat"])

                    def _choose_aff(records: list[dict[str, Any]], default_pid: str, rule: str) -> str:
                        q05, q50, q95, _ = predict_ensemble(ens_members, _encode_batch(records))
                        aq05, aq50, aq95 = apply_affine_transform(q05, q50, q95, aa, ab)
                        lo, med, hi = apply_cqr_intervals(aq05, aq50, aq95, aq)
                        cands = [{"plan_id": r["plan_id"], "lower_s": float(l), "median_s": float(m), "upper_s": float(h)} for r, l, m, h in zip(records, lo, med, hi)]
                        return str(select_plan(cands, query_uid=records[0]["query_uid"], default_plan_id=default_pid, rule=rule)["chosen_plan_id"])

                    selectors.append(("few_shot_affine", "upper", 10, lambda r, d: _choose_aff(r, d, "upper")))
                    selectors.append(("few_shot_affine", "median", 10, lambda r, d: _choose_aff(r, d, "median")))
                elif not allow_partial_methods:
                    raise RuntimeError(f"Fold {fold}: missing affine calibrator; pass --fit-calibrators or --allow-partial-methods")
    elif not allow_partial_methods:
        raise FileNotFoundError(f"Missing ensemble checkpoints under {fold_dir / 'ensemble'}")

    leap_ckpt = fold_dir / "leap_style" / "model.pt"
    if leap_ckpt.exists():
        lm = build_leap_model(feat_cfg, model_cfg)
        lm.load_state_dict(torch.load(leap_ckpt, map_location="cpu", weights_only=False))
        lm.eval()

        def _choose_leap(records: list[dict[str, Any]], default_pid: str) -> str:
            with torch.no_grad():
                scores = lm(**_encode_batch(records)).cpu().numpy()
            cands = [{"plan_id": r["plan_id"], "lower_s": float(s), "median_s": float(s), "upper_s": float(s)} for r, s in zip(records, scores)]
            return str(select_plan(cands, query_uid=records[0]["query_uid"], default_plan_id=default_pid, rule="median")["chosen_plan_id"])

        selectors.append(("leap_style", "rank", 0, _choose_leap))

    return selectors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 4: live interleaved end-to-end latency")
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--plans", type=Path, default=Path("data/processed/plans.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("data/processed/runs.parquet"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--hw", default="configs/hw_target.yaml", help="Hardware YAML path for live execution (or space-separated list for --dry-run)")
    parser.add_argument("--hw-list", nargs="+", default=None, help="Hardware list used only in --dry-run count summary")
    parser.add_argument("--alloc", default=None, help="Allocation ID (e.g. T1, S1, T1_dev)")
    parser.add_argument("--dataset", default="tpch", choices=["tpch", "tpcds", "job"])
    parser.add_argument("--sf", type=int, default=1)
    parser.add_argument("--queries", default=None, help="Optional comma-separated query IDs (e.g. q3,q5)")
    parser.add_argument("--timeout-s", type=float, default=None)
    parser.add_argument("--no-cache", action="store_true", help="Re-execute every selector independently even on identical plan_id")
    parser.add_argument("--fit-calibrators", action="store_true", help="Fit qhat_src/affine strictly from val & calib_pool if calibrators.json absent")
    parser.add_argument("--allow-partial-methods", action="store_true", help="Run available checkpoints if optional calibrators/models are missing")
    parser.add_argument("--cache-policy", default="unspecified", help="Recorded cache policy label in meta JSON (e.g. drop_caches)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned execution count and exit without touching Spark")
    parser.add_argument("--out", type=Path, default=Path("results/csv/exp4_end_to_end_latency.csv"))
    args = parser.parse_args(argv)

    exp_cfg = config.load("configs/experiments.yaml")
    measured_runs = int(exp_cfg["measured_runs"])

    if not args.splits.exists():
        print(f"ERROR: splits file not found: {args.splits}")
        return 1

    splits = pd.read_csv(args.splits)
    if args.dry_run:
        hw_names = args.hw_list or [args.hw]
        v0_test = splits[(splits["role"] == "test") & (splits["query_uid"].str.endswith("-v0"))]["query_uid"].unique()
        n_queries = len(v0_test)
        n_hw = len(hw_names)
        n_methods = len(METHOD_SPECS)
        total_executions = n_queries * n_hw * n_methods * measured_runs
        print("Exp4 dry-run summary:")
        print(f"  variant-0 test queries: {n_queries}")
        print(f"  hardware profiles:      {hw_names} ({n_hw})")
        print(f"  method configurations:  {n_methods}")
        print(f"  measured runs/method:   {measured_runs}")
        print(f"  TOTAL executions:       {total_executions}")
        return 0

    from bd04.common.spark_session import create_spark_session

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    hintsets_cfg = config.load("configs/hintsets.yaml")
    wl_cfg = config.load("configs/workloads.yaml")
    hw_cfg = config.load(args.hw, kind="hw")
    alloc_id = args.alloc or hw_cfg["primary_alloc"]
    hw_id = str(hw_cfg["hw_id"])
    timeout_s = float(args.timeout_s if args.timeout_s is not None else exp_cfg["timeout_s"])
    reg_ratio = float(exp_cfg["regression"]["ratio"])
    reg_delta = float(exp_cfg["regression"]["min_delta_s"])
    seed = int(exp_cfg["seed"])

    measured_path = Path(f"data/processed/hw_measured_{hw_id}.json")
    measured_hw = read_json(measured_path) if measured_path.exists() else None
    resources = build_resources_dict(hw_cfg, alloc_id, measured_hw=measured_hw)

    plans_index = None
    labels_df = None
    if args.fit_calibrators:
        if not args.plans.exists() or not args.runs.exists():
            print("ERROR: --fit-calibrators requires both --plans and --runs.")
            return 1
        plans_list = read_jsonl(args.plans)
        plans_index = {(str(p["query_uid"]), str(p["plan_id"]), str(p["hw_id"]), str(p["alloc_id"])): p for p in plans_list}
        runs_df = pd.read_parquet(args.runs)
        labels_df = aggregate_plan_labels(runs_df, timeout_s_by_hw={"source": timeout_s, "target": timeout_s})

    prefix = f"{args.dataset}-sf{args.sf}-"
    test_rows = splits[
        (splits["role"] == "test")
        & (splits["dataset"] == args.dataset)
        & (splits["query_uid"].str.startswith(prefix))
        & (splits["query_uid"].str.endswith("-v0"))
    ][["fold", "query_uid"]].drop_duplicates()

    if args.queries:
        wanted = {q.strip() for q in args.queries.split(",") if q.strip()}
        test_rows = test_rows[test_rows["query_uid"].apply(lambda u: u.split("-")[2] in wanted)]
    if test_rows.empty:
        print(f"ERROR: no matching v0 test queries found for {args.dataset} sf{args.sf}")
        return 1

    qdir = Path(wl_cfg["datasets"][args.dataset]["query_dir"])
    ts = utc_now_iso()
    sha = git_sha()
    run_id = f"exp4-live-{hw_id}-{alloc_id}-{ts.replace(':', '').replace('-', '')}"
    cache_within_sweep = not args.no_cache

    selectors_by_fold: dict[int, list[tuple[str, str, int, Any]]] = {}
    for fold in sorted(int(f) for f in test_rows["fold"].unique()):
        selectors_by_fold[fold] = load_fold_selectors(
            fold,
            models_dir=args.models_dir,
            feat_cfg=feat_cfg,
            model_cfg=model_cfg,
            splits_df=splits,
            plans_index=plans_index,
            labels_df=labels_df,
            hw_id=hw_id,
            fit_calibrators=args.fit_calibrators,
            allow_partial_methods=args.allow_partial_methods,
        )

    spark = create_spark_session(hw_cfg, alloc_id, app_name="bd04-exp4-live")
    all_rows: list[dict[str, Any]] = []
    try:
        for _, trow in test_rows.sort_values("query_uid").iterrows():
            fold = int(trow["fold"])
            query_uid = str(trow["query_uid"])
            query_id = query_uid.split("-")[2]
            template_id = parse_template_id(args.dataset, query_id)
            sql_file = qdir / f"{query_id}-v0.sql"
            if not sql_file.exists():
                raise FileNotFoundError(f"Missing SQL file: {sql_file}")
            sql = sql_file.read_text(encoding="utf-8")
            sweep_rows = execute_interleaved_query_sweep(
                spark,
                sql=sql,
                hintsets_cfg=hintsets_cfg,
                query_uid=query_uid,
                dataset=args.dataset,
                sf=args.sf,
                query_id=query_id,
                template_id=template_id,
                variant=0,
                hw_id=hw_id,
                alloc_id=alloc_id,
                run_mode=str(hw_cfg["run_mode"]),
                resources=resources,
                selectors=selectors_by_fold[fold],
                measured_runs=measured_runs,
                timeout_s=timeout_s,
                fold=fold,
                run_id=run_id,
                ts=ts,
                sha=sha,
                seed=seed,
                cache_within_sweep=cache_within_sweep,
            )
            all_rows.extend(sweep_rows)
            print(f"Live Exp4 sweep complete: {query_uid} ({len(sweep_rows)} rows)")
    finally:
        spark.stop()

    df = finalize_exp4_dataframe(all_rows, ratio=reg_ratio, min_delta_s=reg_delta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    fail_counts = {
        f"{m}:{r}:K{k}": count_failed_selections(g)
        for (m, r, k), g in df.groupby(["method", "rule", "K"])
    }
    inputs = {str(args.splits): sha256_file(args.splits), str(args.hw): sha256_file(Path(args.hw))}
    write_json(
        args.out.with_suffix(".meta.json"),
        {
            "run_id": run_id,
            "timestamp_utc": ts,
            "execution_mode": "live_interleaved",
            "cache_within_sweep": cache_within_sweep,
            "cache_policy": args.cache_policy,
            "hw_id": hw_id,
            "alloc_id": alloc_id,
            "dataset": args.dataset,
            "sf": args.sf,
            "n_queries": int(test_rows["query_uid"].nunique()),
            "failed_selections": fail_counts,
            "inputs": inputs,
        },
    )
    print(f"Wrote live Exp4 CSV: {args.out} ({len(df)} rows)")
    print(f"Failed selections: {fail_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
