"""Export real TPC-H SF1 Spark 3.5.3 results into web-demo/data/bd04_bundle.json.

No synthetic or mocked numbers — reads directly from results/csv/ and data/processed/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bd04.common.io import read_jsonl, utc_now_iso
from bd04.metrics.coverage import empirical_coverage, mean_log_width
from bd04.metrics.latency import summarize_workload_latency
from bd04.metrics.qerror import summarize_predictions

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "csv"
PROCESSED = ROOT / "data" / "processed"
OUT_JSON = ROOT / "web-demo" / "data" / "bd04_bundle.json"


def _clean_num(val: Any, ndigits: int = 4) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)


def _join_counts(nodes: list[dict[str, Any]]) -> tuple[str, list[str]]:
    joins = [str(n.get("op", "")) for n in nodes if "Join" in str(n.get("op", ""))]
    bhj = sum(1 for j in joins if "BroadcastHashJoin" in j)
    smj = sum(1 for j in joins if "SortMergeJoin" in j)
    shj = sum(1 for j in joins if "ShuffledHashJoin" in j)
    bnlj = sum(1 for j in joins if "BroadcastNestedLoopJoin" in j)
    label = f"{bhj}/{smj}/{shj}" + (f" (+{bnlj} BNLJ)" if bnlj else "")
    return label, joins


def build_bundle() -> dict[str, Any]:
    df1 = pd.read_csv(RESULTS / "exp1_base_reproduction.csv")
    df2 = pd.read_csv(RESULTS / "exp2_uncertainty_calibration.csv")
    df3 = pd.read_csv(RESULTS / "exp3_few_shot_adaptation.csv")
    df4 = pd.read_csv(RESULTS / "exp4_end_to_end_latency.csv")
    df5 = pd.read_csv(RESULTS / "exp5_ablation_and_significance.csv")
    plans = read_jsonl(PROCESSED / "plans.jsonl")
    runs = pd.read_parquet(PROCESSED / "runs.parquet")

    recorded_ts = str(df4["timestamp_utc"].iloc[0]) if not df4.empty else utc_now_iso()

    # Plan index for target/T1_dev
    tgt_plans: dict[tuple[str, str], dict[str, Any]] = {}
    for p in plans:
        if p.get("hw_id") == "target":
            tgt_plans[(str(p["query_uid"]), str(p["plan_id"]))] = p

    # Real run aggregations on target/T1_dev
    tgt_runs = runs[runs["hw_id"] == "target"]
    tgt_lat = tgt_runs.groupby(["query_uid", "plan_id"], as_index=False).agg(
        actual_s=("latency_s", "median"),
        n_runs=("run_idx", "count"),
        aqe_changed=("aqe_changed_plan", "any"),
        status=("status", lambda s: "timeout" if (s == "timeout").any() else ("failed" if (s == "failed").any() else "ok")),
    )
    lat_map = {(r["query_uid"], r["plan_id"]): r for _, r in tgt_lat.iterrows()}

    # Exp1/Exp2 summary
    exp12_summary = []
    for method in ("li2024", "ensemble_raw", "ensemble_cqr"):
        sub = df2[df2["method"] == method]
        s = summarize_predictions(sub["median_s"].astype(float), sub["actual_s"].astype(float))
        if method == "li2024":
            cov, lw = None, None
        else:
            cov = empirical_coverage(sub["lower_s"].astype(float), sub["upper_s"].astype(float), sub["actual_s"].astype(float))
            lw = mean_log_width(sub["lower_s"].astype(float), sub["upper_s"].astype(float))
        exp12_summary.append({
            "method": method,
            "n_plans": int(len(sub)),
            "median_qerror": _clean_num(s["median_qerror"], 3),
            "p90_qerror": _clean_num(s["p90_qerror"], 3),
            "p99_qerror": _clean_num(s["p99_qerror"], 3),
            "coverage": _clean_num(cov, 4),
            "mean_log_width": _clean_num(lw, 3),
        })

    # Exp3 summary
    exp3_summary = []
    for (method, k_val), grp in df3.groupby(["method", "K"]):
        med_qe = float(np.median(grp["q_error"].astype(float)))
        if method == "li2024":
            cov = None
            guarantee = None
        else:
            cov = empirical_coverage(grp["lower_s"].astype(float), grp["upper_s"].astype(float), grp["actual_s"].astype(float))
            gvals = grp["guarantee"].dropna().astype(str).str.lower().tolist()
            guarantee = all(v == "true" for v in gvals) if gvals else None
        exp3_summary.append({
            "method": str(method),
            "K": int(k_val),
            "median_qerror": _clean_num(med_qe, 3),
            "coverage": _clean_num(cov, 4),
            "guarantee": guarantee,
            "n_plans": int(len(grp)),
        })
    exp3_summary.sort(key=lambda r: (r["method"], r["K"]))

    # Exp4 summary on target/T1_dev
    t4 = df4[df4["hw_id"] == "target"]
    cat_tot = float(t4[t4["method"] == "catalyst_aqe"].groupby("query_uid")["total_s"].median().sum())
    li_tot = float(t4[t4["method"] == "li2024"].groupby("query_uid")["total_s"].median().sum())
    exp4_summary = []
    for (method, rule, k_val), grp in t4.groupby(["method", "rule", "K"]):
        per_q = grp.groupby("query_uid")["total_s"].median()
        wl = summarize_workload_latency(per_q.values)
        n_reg = int(grp.groupby("query_uid")["is_regression"].any().sum())
        exp4_summary.append({
            "method": str(method),
            "rule": str(rule),
            "K": int(k_val),
            "total_s": _clean_num(wl["total_s"], 2),
            "median_s": _clean_num(wl["median_s"], 3),
            "p95_s": _clean_num(wl["p95_s"], 2),
            "speedup_vs_catalyst": _clean_num(cat_tot / wl["total_s"], 2),
            "speedup_vs_li2024": _clean_num(li_tot / wl["total_s"], 2),
            "regressions": n_reg,
        })
    exp4_summary.sort(key=lambda r: r["total_s"])

    # Exp5 tests
    exp5_tests = []
    for _, r in df5.iterrows():
        exp5_tests.append({
            "comparison": str(r["comparison"]),
            "metric": str(r["metric"]),
            "method_a": str(r["method_a"]),
            "method_b": str(r["method_b"]),
            "diff": _clean_num(r["diff"], 4),
            "ci_low": _clean_num(r["ci_low"], 4),
            "ci_high": _clean_num(r["ci_high"], 4),
            "n_pairs": int(r["n_pairs"]),
            "p_value": _clean_num(r["p_value"], 4),
            "p_holm": _clean_num(r["p_holm"], 4),
            "effect_size": _clean_num(r["effect_size"], 3),
        })

    # Per-query interactive explorer data (all 22 TPC-H SF1 v0 on target/T1_dev)
    df3_t_li = df3[(df3["method"] == "li2024")].set_index(["query_uid", "plan_id"])
    df3_t_zs = df3[(df3["method"] == "zero_shot")].set_index(["query_uid", "plan_id"])
    df3_t_aff = df3[(df3["method"] == "few_shot_affine") & (df3["K"] == 10)].set_index(["query_uid", "plan_id"])

    featured_ids = {"q3", "q5", "q9"}
    query_uids = sorted(
        t4["query_uid"].unique(),
        key=lambda u: int(u.split("-q")[1].split("-")[0]),
    )
    queries_out = []
    for q_uid in query_uids:
        q_id = q_uid.split("-")[2]  # q3
        qt4 = t4[t4["query_uid"] == q_uid]
        fold = int(qt4["fold"].iloc[0])
        default_pid = str(qt4["default_plan_id"].iloc[0])
        default_actual = float(qt4["default_median_s"].iloc[0])

        # Selections per strategy
        selections: dict[str, dict[str, Any]] = {}
        for key, filt in (
            ("catalyst_aqe", (qt4["method"] == "catalyst_aqe")),
            ("li2024", (qt4["method"] == "li2024")),
            ("median", (qt4["method"] == "few_shot_affine") & (qt4["rule"] == "median")),
            ("upper", (qt4["method"] == "few_shot_affine") & (qt4["rule"] == "upper")),
        ):
            sub = qt4[filt]
            if not sub.empty:
                cpid = str(sub["chosen_plan_id"].iloc[0])
                cact = float(sub["latency_s"].median())
                selections[key] = {
                    "plan_id": cpid,
                    "actual_s": _clean_num(cact, 3),
                    "speedup_vs_default": _clean_num(default_actual / max(cact, 0.001), 2),
                    "is_regression": bool(sub["is_regression"].any()),
                }

        cands = []
        for (qu, pid), prec in sorted(tgt_plans.items()):
            if qu != q_uid:
                continue
            lrow = lat_map.get((qu, pid))
            if lrow is None:
                continue
            j_label, j_list = _join_counts(prec.get("nodes", []))
            li_pred = df3_t_li.loc[(qu, pid), "median_s"] if (qu, pid) in df3_t_li.index else None
            if isinstance(li_pred, pd.Series):
                li_pred = li_pred.iloc[0]

            def _get_vals(idx_df):
                if (qu, pid) not in idx_df.index:
                    return None, None, None
                row = idx_df.loc[(qu, pid)]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                return _clean_num(row["lower_s"], 3), _clean_num(row["median_s"], 3), _clean_num(row["upper_s"], 3)

            cqr_lo, cqr_med, cqr_hi = _get_vals(df3_t_zs)
            aff_lo, aff_med, aff_hi = _get_vals(df3_t_aff)
            cands.append({
                "plan_id": pid,
                "hintset_aliases": prec.get("hintset_aliases", []),
                "is_default": bool(pid == default_pid),
                "joins": j_label,
                "join_list": j_list,
                "n_nodes": len(prec.get("nodes", [])),
                "actual_s": _clean_num(lrow["actual_s"], 3),
                "n_runs": int(lrow["n_runs"]),
                "status": str(lrow["status"]),
                "aqe_changed": bool(lrow["aqe_changed"]),
                "li2024_pred_s": _clean_num(li_pred, 3),
                "cqr_lower_s": cqr_lo,
                "cqr_median_s": cqr_med,
                "cqr_upper_s": cqr_hi,
                "aff_lower_s": aff_lo,
                "aff_median_s": aff_med,
                "aff_upper_s": aff_hi,
            })
        cands.sort(key=lambda c: (not c["is_default"], c["actual_s"] or 9999.0))

        queries_out.append({
            "query_uid": q_uid,
            "query_id": q_id,
            "featured": q_id in featured_ids,
            "fold": fold,
            "default_plan_id": default_pid,
            "default_actual_s": _clean_num(default_actual, 3),
            "selections": selections,
            "candidates": cands,
        })

    # KPI summary
    src_runs = runs[runs["hw_id"] == "source"]
    src_med = float(src_runs["latency_s"].median())
    tgt_med = float(tgt_runs["latency_s"].median())
    bd04_row = next(r for r in exp4_summary if r["method"] == "few_shot_affine" and r["rule"] == "upper")
    li_row = next(r for r in exp4_summary if r["method"] == "li2024")
    cat_row = next(r for r in exp4_summary if r["method"] == "catalyst_aqe")
    cqr_row = next(r for r in exp12_summary if r["method"] == "ensemble_cqr")
    raw_row = next(r for r in exp12_summary if r["method"] == "ensemble_raw")

    bundle = {
        "meta": {
            "project": "BD-04: Uncertainty-Aware Learned Cost Model with Few-Shot Hardware Adaptation",
            "mode": "REPLAY",
            "banner": "REPLAY MODE — Real Apache Spark 3.5.3 Docker Executions (S1_dev → T1_dev)",
            "recorded_at_utc": recorded_ts,
            "exported_at_utc": utc_now_iso(),
            "spark_version": "3.5.3",
            "dataset": "TPC-H SF1 (v0, all 22 templates)",
            "total_runs": int(len(runs)),
            "source": {
                "alloc_id": "S1_dev",
                "spec": "2 executors × 1.5 GB RAM, 2 cores each (unthrottled)",
                "runs": int(len(src_runs)),
                "status_counts": {k: int(v) for k, v in src_runs["status"].value_counts().to_dict().items()},
                "median_latency_s": _clean_num(src_med, 3),
            },
            "target": {
                "alloc_id": "T1_dev",
                "spec": "2 executors × 1.0 GB RAM, 1 core each, shuffle_partitions=16 (unthrottled laptop profile)",
                "runs": int(len(tgt_runs)),
                "status_counts": {k: int(v) for k, v in tgt_runs["status"].value_counts().to_dict().items()},
                "median_latency_s": _clean_num(tgt_med, 3),
            },
            "target_over_source_ratio": _clean_num(tgt_med / src_med, 2),
            "honest_notes": [
                "Target/source median latency ratio is below the T1.7 >= 1.3x gate because T1_dev ran unthrottled on the same laptop CPU with shuffle_partitions=16 vs 32.",
                "TPC-H SF1 v0 alone yields 4–5 calibration queries per fold (calib_pool); K=5, 10, 20 therefore share effective K=4–5 with guarantee=false.",
                "exp4 replays recorded runs.parquet latencies with real measured inference selection_ms (not yet a live interleaved re-execution sweep).",
                "Spark 3.5.3 omits est_rows on 85.0% of plan nodes (88.5% of join nodes); est_bytes is missing on 1.0% (0.0% of join nodes).",
            ],
        },
        "kpis": {
            "speedup_vs_li2024": bd04_row["speedup_vs_li2024"],
            "speedup_vs_catalyst": bd04_row["speedup_vs_catalyst"],
            "cqr_coverage_pct": _clean_num((cqr_row["coverage"] or 0.0) * 100.0, 1),
            "raw_coverage_pct": _clean_num((raw_row["coverage"] or 0.0) * 100.0, 1),
            "p95_bd04_s": bd04_row["p95_s"],
            "p95_li2024_s": li_row["p95_s"],
            "p95_catalyst_s": cat_row["p95_s"],
            "total_bd04_s": bd04_row["total_s"],
            "total_li2024_s": li_row["total_s"],
            "total_catalyst_s": cat_row["total_s"],
        },
        "exp12_summary": exp12_summary,
        "exp3_summary": exp3_summary,
        "exp4_summary": exp4_summary,
        "exp5_tests": exp5_tests,
        "queries": queries_out,
    }
    return bundle


def main() -> int:
    bundle = build_bundle()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(bundle, indent=2, allow_nan=False)
    OUT_JSON.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({len(text):,} bytes, {len(bundle['queries'])} queries, allow_nan=False OK)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
