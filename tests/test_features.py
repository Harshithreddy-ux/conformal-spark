"""Unit tests for base_model features, explicit op/join encoding, missing stats, and word2vec (T2.1 + audit fix)."""
from __future__ import annotations

import numpy as np
import pytest

from bd04.base_model.data_stats import RAW_DATA_DIM, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.word2vec import embed_node_tokens, tokenize_node_text, train_word2vec
from bd04.common import config


def _fixture_plan(n_nodes: int = 4, join_op: str = "SortMergeJoin", est_rows: float = 1500.0) -> dict:
    """Synthetic fixture plan strictly for unit tests (is_fixture=true)."""
    nodes = [
        {"idx": 0, "op": "FileScan", "text": "FileScan orders /data/parquet/orders/part-0.parquet o.o_orderkey#12", "children": [], "est_rows": est_rows, "est_bytes": est_rows * 80.0, "tables": ["orders"]},
        {"idx": 1, "op": "FileScan", "text": "FileScan lineitem l.l_shipdate >= '1995-03-15' AND l.l_qty > 10", "children": [], "est_rows": est_rows * 4.0, "est_bytes": est_rows * 360.0, "tables": ["lineitem"]},
        {"idx": 2, "op": join_op, "text": f"{join_op} [o_orderkey#12], [l_orderkey#34] plan_id=9", "children": [0, 1], "est_rows": -1.0, "est_bytes": -1.0, "tables": []},
        {"idx": 3, "op": "HashAggregate", "text": "HashAggregate keys=[l_orderkey#34]", "children": [2], "est_rows": -1.0, "est_bytes": -1.0, "tables": []},
    ]
    if n_nodes > 4:
        for i in range(4, n_nodes):
            nodes.append({"idx": i, "op": "Project", "text": f"Project col{i}", "children": [i - 1], "est_rows": -1.0, "est_bytes": -1.0, "tables": []})
    return {
        "query_uid": "tpch-sf1-q3-v0",
        "plan_id": f"plan_{join_op}",
        "is_fixture": True,
        "resources": {
            "num_executors": 2.0, "cores_per_executor": 4.0, "executor_memory_gb": 8.0,
            "driver_memory_gb": 4.0, "total_cores": 8.0, "total_executor_memory_gb": 16.0,
            "disk_read_mbps": 2000.0, "disk_write_mbps": 1200.0, "net_gbps": 10.0,
            "storage_is_nvme": 1.0, "shuffle_partitions": 64.0, "data_size_gb": 1.0,
        },
        "nodes": nodes,
    }


def test_tokenize_drops_paths_ids_and_normalizes_literals() -> None:
    toks = tokenize_node_text("FileScan /data/parquet/t.parquet t.x#123 >= '1995-03-15' AND y = 42 AND z = 'abc'")
    assert "#123" not in toks
    assert "/data/parquet/t.parquet" not in toks
    assert "<date>" in toks
    assert "<num>" in toks
    assert "<str>" in toks


def test_feature_shapes_explicit_op_and_missingness_flags() -> None:
    feat_cfg = config.load("configs/features.yaml")
    plan = _fixture_plan(join_op="SortMergeJoin")
    w2v = train_word2vec([plan], dim=64, epochs=5, seed=2026)
    _, tbl_emb = train_data_ae(
        {"orders": np.ones(RAW_DATA_DIM, dtype=np.float32), "lineitem": np.zeros(RAW_DATA_DIM, dtype=np.float32)},
        dims=(32, 16, 8), epochs=5, seed=2026,
    )
    enc = encode_plan(plan, w2v, tbl_emb, feat_cfg, w2v_dim=64)
    batch = collate_plans([enc, enc])

    assert batch["node_sem"].shape == (2, 256, 64)
    assert batch["node_op"].shape == (2, 256, len(feat_cfg["op_vocab"]))
    assert batch["node_struct"].shape == (2, 256, 256)
    assert batch["node_stats"].shape == (2, 256, 12)
    assert batch["plan_joins"].shape == (2, len(feat_cfg["join_ops"]))
    assert batch["res"].shape == (2, 12)
    assert batch["mask"].shape == (2, 256)
    assert batch["mask"].dtype.is_floating_point is False

    # Missingness flags: node 0 has est_rows=1500 (>=0 -> 0.0), node 2 has est_rows=-1 (missing -> 1.0)
    assert enc["node_stats"][0, 2] == 0.0
    assert enc["node_stats"][2, 2] == 1.0
    assert enc["node_stats"][2, 3] == 1.0

    # Child/parent signs
    assert batch["node_struct"][0, 2, 0] == 1.0
    assert batch["node_struct"][0, 0, 2] == -1.0


def test_different_join_plans_of_same_query_have_distinct_explicit_features() -> None:
    feat_cfg = config.load("configs/features.yaml")
    joins = ["BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin", "BroadcastNestedLoopJoin"]
    plans = [_fixture_plan(16, join_op=j) for j in joins]
    w2v = train_word2vec(plans[:1], dim=64, epochs=2, seed=2026)  # only BHJ in w2v!
    encs = [encode_plan(p, w2v, {}, feat_cfg) for p in plans]

    # Even with OOV join tokens in word2vec, explicit node_op and plan_joins distinguish EVERY plan!
    for i in range(len(encs)):
        for j in range(i + 1, len(encs)):
            assert not np.array_equal(encs[i]["node_op"], encs[j]["node_op"])
            assert not np.array_equal(encs[i]["plan_joins"], encs[j]["plan_joins"])


def test_word2vec_vocab_only_from_train_and_unk_is_zero() -> None:
    plan_train = _fixture_plan()
    w2v = train_word2vec([plan_train], dim=64, epochs=5, seed=2026)
    assert "unseen_test_operator_xyz" not in w2v.wv
    unk_vec = embed_node_tokens(["unseen_test_operator_xyz"], w2v, dim=64)
    assert np.all(unk_vec == 0.0)


def test_oversize_plan_raises_never_truncates() -> None:
    feat_cfg = config.load("configs/features.yaml")
    plan_train = _fixture_plan(4)
    w2v = train_word2vec([plan_train], dim=64, epochs=2, seed=2026)
    big_plan = _fixture_plan(257)
    with pytest.raises(ValueError, match="exceeding max_nodes=256"):
        encode_plan(big_plan, w2v, {}, feat_cfg, w2v_dim=64)
