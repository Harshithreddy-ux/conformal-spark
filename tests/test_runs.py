"""Unit tests for resumable runs.parquet persistence and deduplication (T1.6)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from bd04.common.ids import make_run_key
from bd04.plan_extractor.runner import RUNS_COLUMNS, append_runs_parquet, load_existing_run_keys


def test_append_runs_deduplicates_on_run_key(tmp_path: Path) -> None:
    runs_path = tmp_path / "runs.parquet"
    rk0 = make_run_key("tpch-sf1-q3-v0", "abc123def456", "source", "S1", 0)
    row = {
        "run_key": rk0,
        "query_uid": "tpch-sf1-q3-v0",
        "plan_id": "abc123def456",
        "hw_id": "source",
        "alloc_id": "S1",
        "run_idx": 0,
        "latency_s": 1.25,
        "planning_ms": 12.0,
        "status": "ok",
        "final_plan_id": "abc123def456",
        "aqe_changed_plan": False,
        "run_mode": "docker",
        "spark_version": "3.5.3",
        "started_at_utc": "2026-12-27T05:00:00Z",
    }
    added1 = append_runs_parquet(runs_path, [row])
    assert added1 == 1
    assert rk0 in load_existing_run_keys(runs_path)

    # Re-appending the same run_key must add 0 rows
    added2 = append_runs_parquet(runs_path, [row])
    assert added2 == 0
    df = pd.read_parquet(runs_path)
    assert list(df.columns) == RUNS_COLUMNS
    assert len(df) == 1
