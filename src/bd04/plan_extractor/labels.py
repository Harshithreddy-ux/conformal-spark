"""Plan-level label aggregation with strict failed/timeout handling and missing-stats diagnostics.

Rules:
  - `status == 'failed'`: Excluded from training labels (`train_eligible=False`).
    Kept in evaluation (`eval_eligible=True`) and counted as a failure if selected.
  - `status == 'timeout'`: Kept as a **censored lower bound** (`is_censored=True`,
    `actual_s = timeout_s`), never averaged/mixed with fast `ok` runs via median.
    NOT dropped from calibration or coverage.
  - `status == 'ok'`: `actual_s = median(latency_s)`, `is_censored=False`,
    eligible for training, calibration, and evaluation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def aggregate_plan_labels(
    runs_df: pd.DataFrame,
    *,
    timeout_s_by_hw: dict[str, float] | None = None,
    default_timeout_s: float = 300.0,
) -> pd.DataFrame:
    """Aggregate execution-level `runs.parquet` rows into clean per-plan labels."""
    cols = [
        "query_uid", "plan_id", "hw_id", "alloc_id",
        "actual_s", "collect_s", "status", "is_censored",
        "train_eligible", "calib_eligible", "eval_eligible",
        "n_runs", "n_timeout", "n_failed", "run_mode",
    ]
    if runs_df.empty:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for (q_uid, pid, hw_id, alloc_id), grp in runs_df.groupby(
        ["query_uid", "plan_id", "hw_id", "alloc_id"], sort=False
    ):
        statuses = grp["status"].astype(str)
        n_failed = int((statuses == "failed").sum())
        n_timeout = int((statuses == "timeout").sum())
        collect_s = float(grp["latency_s"].astype(float).sum())
        run_mode = str(grp["run_mode"].iloc[0])

        if n_failed > 0:
            status = "failed"
            actual_s = float(np.median(grp["latency_s"].astype(float)))
            is_censored = False
            train_eligible = False
            calib_eligible = False
        elif n_timeout > 0:
            status = "timeout"
            t_bound = (
                float(timeout_s_by_hw[str(hw_id)])
                if timeout_s_by_hw and str(hw_id) in timeout_s_by_hw
                else float(max(grp.loc[statuses == "timeout", "latency_s"].astype(float).max(), default_timeout_s))
            )
            # Censored lower bound: never mix timeout with faster ok runs via median
            actual_s = t_bound
            is_censored = True
            train_eligible = True
            calib_eligible = True
        else:
            status = "ok"
            actual_s = float(np.median(grp["latency_s"].astype(float)))
            is_censored = False
            train_eligible = True
            calib_eligible = True

        records.append(
            {
                "query_uid": str(q_uid),
                "plan_id": str(pid),
                "hw_id": str(hw_id),
                "alloc_id": str(alloc_id),
                "actual_s": actual_s,
                "collect_s": collect_s,
                "status": status,
                "is_censored": is_censored,
                "train_eligible": train_eligible,
                "calib_eligible": calib_eligible,
                "eval_eligible": True,
                "n_runs": int(len(grp)),
                "n_timeout": n_timeout,
                "n_failed": n_failed,
                "run_mode": run_mode,
            }
        )
    return pd.DataFrame(records, columns=cols)


def summarize_missing_stats(plans: list[dict[str, Any]]) -> dict[str, Any]:
    """Report how many total nodes and join nodes are missing est_rows / est_bytes (-1)."""
    total_nodes = 0
    miss_rows = 0
    miss_bytes = 0
    join_nodes = 0
    join_miss_rows = 0
    join_miss_bytes = 0

    for rec in plans:
        for n in rec.get("nodes", []):
            total_nodes += 1
            er = float(n.get("est_rows", -1.0))
            eb = float(n.get("est_bytes", -1.0))
            is_join = "Join" in str(n.get("op", "")) or "CartesianProduct" in str(n.get("op", ""))
            if er < 0:
                miss_rows += 1
            if eb < 0:
                miss_bytes += 1
            if is_join:
                join_nodes += 1
                if er < 0:
                    join_miss_rows += 1
                if eb < 0:
                    join_miss_bytes += 1

    return {
        "total_nodes": total_nodes,
        "missing_est_rows": miss_rows,
        "missing_est_rows_pct": round(100.0 * miss_rows / max(total_nodes, 1), 1),
        "missing_est_bytes": miss_bytes,
        "missing_est_bytes_pct": round(100.0 * miss_bytes / max(total_nodes, 1), 1),
        "join_nodes": join_nodes,
        "join_missing_est_rows": join_miss_rows,
        "join_missing_est_rows_pct": round(100.0 * join_miss_rows / max(join_nodes, 1), 1),
        "join_missing_est_bytes": join_miss_bytes,
        "join_missing_est_bytes_pct": round(100.0 * join_miss_bytes / max(join_nodes, 1), 1),
    }
