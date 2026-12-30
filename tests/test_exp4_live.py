"""Unit tests for live interleaved Exp4 orchestration (synthetic stubs strictly inside tests/)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


def _load_exp4():
    path = Path("experiments/exp4_end_to_end_latency.py")
    spec = importlib.util.spec_from_file_location("exp4_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exp4_live_sweep_executes_without_replay_and_honors_no_cache(monkeypatch, tmp_path: Path) -> None:
    exp4 = _load_exp4()
    exec_calls: list[str] = []

    def _fake_generate(_spark, **kwargs):
        recs = [
            {"plan_id": "plan_def", "is_default": True, "nodes": []},
            {"plan_id": "plan_fast", "is_default": False, "nodes": []},
        ]
        return recs, {"plan_def": "H0_default", "plan_fast": "H2_bhj_100m"}, 12.5

    def _fake_parse(_df, use_pre_exec=True, extract_stats=True):
        # Match whichever hint was injected in _FakeSess.sql
        return _df["pid"], []

    def _fake_exec(_sess, sql, timeout_s, job_group=""):
        exec_calls.append(job_group)
        if "-plan_def-" in job_group:
            return "ok", 4.0, 1.0, "plan_def", False
        return "ok", 2.0, 1.0, "plan_fast", False

    class _FakeConf:
        def set(self, _k, _v):
            pass

    class _FakeSess:
        conf = _FakeConf()

        def sql(self, s: str):
            pid = "plan_fast" if "BROADCAST" in s else "plan_def"
            return {"pid": pid, "sql": s}

    class _FakeSpark:
        def newSession(self):
            return _FakeSess()

    monkeypatch.setattr(exp4, "generate_candidates_for_query", _fake_generate)
    monkeypatch.setattr(exp4, "parse_spark_dataframe", _fake_parse)
    monkeypatch.setattr(exp4, "execute_with_timeout", _fake_exec)

    hintsets_cfg = {
        "common": {},
        "hintsets": {
            "H0_default": {"conf": {}, "hint": None},
            "H2_bhj_100m": {"conf": {"spark.sql.autoBroadcastJoinThreshold": "104857600"}, "hint": "BROADCAST"},
        },
    }
    selectors = [
        ("catalyst_aqe", "default", 0, lambda _r, d: d),
        ("li2024", "median", 0, lambda _r, _d: "plan_fast"),
        ("ensemble_cqr", "upper", 0, lambda _r, _d: "plan_fast"),
    ]

    # cache_within_sweep=False must execute both li2024 and ensemble_cqr live (3 * (1 warmup + 2 measured) = 9)
    rows_uncached = exp4.execute_interleaved_query_sweep(
        _FakeSpark(),
        sql="SELECT * FROM orders a JOIN lineitem b ON a.o_orderkey = b.l_orderkey",
        hintsets_cfg=hintsets_cfg,
        query_uid="tpch-sf1-q3-v0",
        dataset="tpch",
        sf=1,
        query_id="q3",
        template_id="3",
        variant=0,
        hw_id="target",
        alloc_id="T1",
        run_mode="docker",
        resources={"num_executors": 2.0},
        selectors=selectors,
        measured_runs=2,
        timeout_s=30.0,
        fold=0,
        run_id="unit-live",
        ts="2026-12-29T00:00:00Z",
        sha="deadbee",
        seed=2026,
        cache_within_sweep=False,
    )
    assert len(exec_calls) == 9  # 3 selectors x (1 warmup + 2 measured)
    df = exp4.finalize_exp4_dataframe(rows_uncached, ratio=1.10, min_delta_s=1.0)
    assert len(df) == 6
    assert float(df[df["method"] == "catalyst_aqe"]["selection_ms"].iloc[0]) == 0.0
    assert float(df[df["method"] == "li2024"]["selection_ms"].iloc[0]) >= 12.5
    assert bool(df[df["method"] == "catalyst_aqe"]["is_regression"].any()) is False
    # Check CSV schema compatibility
    assert list(df.columns) == exp4.CSV_HEADER


def test_exp4_dry_run_exits_zero(tmp_path: Path) -> None:
    exp4 = _load_exp4()
    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        [
            {"fold": 0, "role": "test", "dataset": "tpch", "query_uid": "tpch-sf1-q3-v0"},
            {"fold": 0, "role": "test", "dataset": "tpch", "query_uid": "tpch-sf1-q5-v0"},
        ]
    ).to_csv(splits, index=False)
    rc = exp4.main(["--splits", str(splits), "--dry-run"])
    assert rc == 0
