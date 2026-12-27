"""Unit tests for demo CLI formatting and replay banner (T5.5)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("demo_cli", ROOT / "demo" / "cli.py")
demo_cli = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(demo_cli)


def test_format_demo_table_replay_banner_and_speedup() -> None:
    rows = [
        {
            "plan_id": "aaa111bbb222",
            "hintset_aliases": ["H0_default"],
            "joins": "1/1/0",
            "lower_s": 4.0,
            "median_s": 6.0,
            "upper_s": 12.0,
            "chosen": False,
            "default": True,
            "actual_s": 10.0,
        },
        {
            "plan_id": "ccc333ddd444",
            "hintset_aliases": ["H3_merge"],
            "joins": "0/2/0",
            "lower_s": 3.5,
            "median_s": 4.5,
            "upper_s": 6.0,
            "chosen": True,
            "default": False,
            "actual_s": 5.0,
        },
    ]
    out = demo_cli.format_demo_table(rows, mode="replay", timestamp="2026-12-27T07:00:00Z", overhead_ms=15.2)
    assert "REPLAY: recorded 2026-12-27T07:00:00Z" in out
    assert "plan_id | hint sets | joins (BHJ/SMJ/SHJ) | lower_s | median_s | upper_s | chosen | default | actual_s" in out
    assert "Speed-up (default/chosen): 2.00x" in out
    assert "15.2 ms" in out


def test_count_join_types() -> None:
    nodes = [
        {"op": "BroadcastHashJoin"},
        {"op": "SortMergeJoin"},
        {"op": "SortMergeJoin"},
        {"op": "ShuffledHashJoin"},
    ]
    assert demo_cli.count_join_types(nodes) == "1/2/1"
