"""Resumable plan execution runner with timeout cancellation (ARCHITECTURE.md §1.3)."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bd04.common.ids import make_run_key
from bd04.common.io import utc_now_iso
from bd04.plan_extractor.candidates import inject_join_hint
from bd04.plan_extractor.parse import parse_spark_dataframe

RUNS_COLUMNS = [
    "run_key",
    "query_uid",
    "plan_id",
    "hw_id",
    "alloc_id",
    "run_idx",
    "latency_s",
    "planning_ms",
    "status",
    "final_plan_id",
    "aqe_changed_plan",
    "run_mode",
    "spark_version",
    "started_at_utc",
]


def load_existing_run_keys(runs_path: Path) -> set[str]:
    if not runs_path.exists():
        return set()
    df = pd.read_parquet(runs_path, columns=["run_key"])
    return set(df["run_key"].astype(str).tolist())


def append_runs_parquet(runs_path: Path, new_rows: list[dict[str, Any]]) -> int:
    """Append rows to runs.parquet with exact column order, deduplicating by run_key."""
    if not new_rows:
        return 0
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(new_rows, columns=RUNS_COLUMNS)
    if runs_path.exists():
        existing_df = pd.read_parquet(runs_path)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["run_key"], keep="first")
        added = len(combined) - len(existing_df)
    else:
        combined = new_df.drop_duplicates(subset=["run_key"], keep="first")
        added = len(combined)
    table = pa.Table.from_pandas(combined[RUNS_COLUMNS], preserve_index=False)
    tmp_path = runs_path.with_suffix(runs_path.suffix + ".tmp")
    pq.write_table(table, tmp_path)
    tmp_path.replace(runs_path)
    return added


def execute_with_timeout(
    spark_session,
    sql: str,
    timeout_s: float,
    job_group: str,
) -> tuple[str, float, float, str, bool]:
    """Execute a SQL query via noop write with a timer-based Spark jobGroup cancellation.

    Returns (status, latency_s, planning_ms, final_plan_id, aqe_changed_plan).
    """
    sc = spark_session.sparkContext
    sc.setJobGroup(job_group, f"bd04:{job_group}", interruptOnCancel=True)
    timed_out = threading.Event()

    def _cancel() -> None:
        timed_out.set()
        try:
            sc.cancelJobGroup(job_group)
        except Exception:
            pass

    t_plan0 = time.perf_counter()
    df = spark_session.sql(sql)
    pre_plan_id, _ = parse_spark_dataframe(df, use_pre_exec=True, extract_stats=False)
    planning_ms = (time.perf_counter() - t_plan0) * 1000.0

    timer = threading.Timer(timeout_s, _cancel)
    timer.daemon = True
    t0 = time.perf_counter()
    status = "ok"
    final_plan_id = ""
    aqe_changed = False
    try:
        timer.start()
        df.write.format("noop").mode("overwrite").save()
        latency_s = time.perf_counter() - t0
        if timed_out.is_set():
            status = "timeout"
            latency_s = float(timeout_s)
        else:
            final_plan_id, _ = parse_spark_dataframe(df, use_pre_exec=False, extract_stats=False)
            aqe_changed = final_plan_id != pre_plan_id
    except Exception:
        if timed_out.is_set():
            status = "timeout"
            latency_s = float(timeout_s)
        else:
            status = "failed"
            latency_s = time.perf_counter() - t0
    finally:
        timer.cancel()
        try:
            sc.clearJobGroup()
        except Exception:
            pass
    return status, latency_s, planning_ms, final_plan_id, aqe_changed


def run_candidate_plan(
    spark,
    *,
    sql: str,
    hintsets_cfg: dict[str, Any],
    hintset_name: str,
    query_uid: str,
    dataset: str,
    sf: int,
    plan_id: str,
    hw_id: str,
    alloc_id: str,
    run_mode: str,
    warmup_runs: int,
    measured_runs: int,
    timeout_s: float,
    existing_keys: set[str],
) -> list[dict[str, Any]]:
    """Run 1 warm-up (discarded) + N measured runs, skipping run_keys already recorded."""
    needed_indices = [
        idx
        for idx in range(measured_runs)
        if make_run_key(query_uid, plan_id, hw_id, alloc_id, idx) not in existing_keys
    ]
    if not needed_indices:
        return []

    sess = spark.newSession()
    for k, v in hintsets_cfg["common"].items():
        sess.conf.set(k, str(v))
    hs_spec = hintsets_cfg["hintsets"][hintset_name]
    for k, v in hs_spec["conf"].items():
        sess.conf.set(k, str(v))
    sess.sql(f"USE {dataset}_sf{sf}")
    hinted_sql = inject_join_hint(sql, hs_spec["hint"])

    rows: list[dict[str, Any]] = []
    spark_version = str(spark.version)

    # Warm-up runs (discarded unless timeout)
    for w in range(warmup_runs):
        status, lat, plan_ms, final_pid, aqe = execute_with_timeout(
            sess, hinted_sql, timeout_s, job_group=f"{query_uid}-{plan_id}-w{w}"
        )
        if status == "timeout":
            rk = make_run_key(query_uid, plan_id, hw_id, alloc_id, needed_indices[0])
            rows.append(
                {
                    "run_key": rk,
                    "query_uid": query_uid,
                    "plan_id": plan_id,
                    "hw_id": hw_id,
                    "alloc_id": alloc_id,
                    "run_idx": needed_indices[0],
                    "latency_s": float(timeout_s),
                    "planning_ms": plan_ms,
                    "status": "timeout",
                    "final_plan_id": final_pid,
                    "aqe_changed_plan": aqe,
                    "run_mode": run_mode,
                    "spark_version": spark_version,
                    "started_at_utc": utc_now_iso(),
                }
            )
            existing_keys.add(rk)
            return rows

    for idx in needed_indices:
        rk = make_run_key(query_uid, plan_id, hw_id, alloc_id, idx)
        started = utc_now_iso()
        status, lat, plan_ms, final_pid, aqe = execute_with_timeout(
            sess, hinted_sql, timeout_s, job_group=f"{query_uid}-{plan_id}-r{idx}"
        )
        rows.append(
            {
                "run_key": rk,
                "query_uid": query_uid,
                "plan_id": plan_id,
                "hw_id": hw_id,
                "alloc_id": alloc_id,
                "run_idx": idx,
                "latency_s": lat,
                "planning_ms": plan_ms,
                "status": status,
                "final_plan_id": final_pid,
                "aqe_changed_plan": aqe,
                "run_mode": run_mode,
                "spark_version": spark_version,
                "started_at_utc": started,
            }
        )
        existing_keys.add(rk)
        if status == "timeout":
            break
    return rows
