"""Unit tests for hint injection and plan parsing/normalization (T1.5)."""
from __future__ import annotations

from bd04.plan_extractor.candidates import inject_join_hint
from bd04.plan_extractor.parse import (
    build_resources_dict,
    compute_normalized_plan_string,
    normalize_node_text,
    plan_id_from_nodes,
)
from bd04.common import config


def test_inject_join_hint_merge() -> None:
    sql = "SELECT a.id, b.val FROM orders a JOIN lineitem b ON a.o_orderkey = b.l_orderkey"
    hinted = inject_join_hint(sql, "MERGE")
    assert "/*+ MERGE(a, b) */" in hinted or "/*+ MERGE(a,b) */" in hinted


def test_inject_join_hint_none_is_noop() -> None:
    sql = "SELECT * FROM orders"
    assert inject_join_hint(sql, None) == sql


def test_normalize_node_text_strips_expr_and_plan_ids() -> None:
    raw = "SortMergeJoin [o_orderkey#123], [l_orderkey#456], Inner  plan_id=78"
    assert normalize_node_text(raw) == "SortMergeJoin [o_orderkey], [l_orderkey], Inner"


def test_plan_id_deterministic_and_sensitive_to_operator() -> None:
    nodes_a = [
        {"idx": 0, "op": "FileScan", "text": "FileScan orders", "children": []},
        {"idx": 1, "op": "FileScan", "text": "FileScan lineitem", "children": []},
        {"idx": 2, "op": "SortMergeJoin", "text": "SortMergeJoin", "children": [0, 1]},
    ]
    nodes_b = [
        {"idx": 0, "op": "FileScan", "text": "FileScan orders", "children": []},
        {"idx": 1, "op": "FileScan", "text": "FileScan lineitem", "children": []},
        {"idx": 2, "op": "BroadcastHashJoin", "text": "BroadcastHashJoin", "children": [0, 1]},
    ]
    assert plan_id_from_nodes(nodes_a) == plan_id_from_nodes(nodes_a)
    assert plan_id_from_nodes(nodes_a) != plan_id_from_nodes(nodes_b)
    norm = compute_normalized_plan_string(nodes_a)
    assert norm.startswith("0|SortMergeJoin\n1|FileScan orders\n1|FileScan lineitem")


def test_build_resources_dict_matches_features_order() -> None:
    hw_cfg = config.load("configs/hw_source.yaml")
    feat_cfg = config.load("configs/features.yaml")
    res = build_resources_dict(hw_cfg, "S1", data_size_gb=1.0)
    assert list(res.keys()) == feat_cfg["res_order"]
    assert res["storage_is_nvme"] == 1.0
    assert res["total_cores"] == 8.0
