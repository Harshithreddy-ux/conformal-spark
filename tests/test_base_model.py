"""Unit tests for RAAL encoder, ranking distinct join plans of one query, and checkpointing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from bd04.base_model.data_stats import train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, make_synthetic_fixture, save_artifacts, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config


def _same_query_join_fixture(feat_cfg: dict) -> tuple[list[dict], np.ndarray]:
    """Synthetic fixture: 16-node query with 4 distinct join strategies and identical stats/res."""
    res = {
        "num_executors": 2.0, "cores_per_executor": 2.0, "executor_memory_gb": 1.5,
        "driver_memory_gb": 1.0, "total_cores": 4.0, "total_executor_memory_gb": 3.0,
        "disk_read_mbps": 2000.0, "disk_write_mbps": 1200.0, "net_gbps": 10.0,
        "storage_is_nvme": 1.0, "shuffle_partitions": 32.0, "data_size_gb": 1.0,
    }
    specs = [
        ("BroadcastHashJoin", "BroadcastHashJoin", 0.9),
        ("SortMergeJoin", "SortMergeJoin", 1.8),
        ("ShuffledHashJoin", "ShuffledHashJoin", 3.5),
        ("BroadcastNestedLoopJoin", "BroadcastNestedLoopJoin", 15.0),
    ]
    plans, lats = [], []
    for j1, j2, lat in specs:
        nodes = [
            {"idx": 0, "op": "FileScan", "text": "FileScan orders", "children": [], "est_rows": 1500000.0, "est_bytes": 40000000.0, "tables": ["orders"]},
            {"idx": 1, "op": "FileScan", "text": "FileScan lineitem", "children": [], "est_rows": 6001215.0, "est_bytes": 170000000.0, "tables": ["lineitem"]},
            {"idx": 2, "op": "FileScan", "text": "FileScan customer", "children": [], "est_rows": 150000.0, "est_bytes": 8000000.0, "tables": ["customer"]},
            {"idx": 3, "op": j1, "text": f"{j1} [custkey], [custkey]", "children": [0, 2], "est_rows": -1.0, "est_bytes": -1.0, "tables": []},
            {"idx": 4, "op": j2, "text": f"{j2} [orderkey], [orderkey]", "children": [1, 3], "est_rows": -1.0, "est_bytes": -1.0, "tables": []},
        ]
        # Pad with 11 identical interior nodes to mimic a 16-node TPC-H q3 plan
        prev = 4
        for idx in range(5, 16):
            nodes.append({"idx": idx, "op": "Project", "text": "Project col", "children": [prev], "est_rows": -1.0, "est_bytes": -1.0, "tables": []})
            prev = idx
        plans.append({"query_uid": "tpch-sf1-q3-v0", "plan_id": f"{j1}_{j2}", "is_fixture": True, "resources": res, "nodes": nodes})
        lats.append(lat)
    return plans, np.asarray(lats, dtype=np.float32)


def test_forward_backward_shapes_and_no_nans() -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(4, feat_cfg, seed=2026)
    w2v = train_word2vec(plans, dim=64, epochs=2, seed=2026)
    _, tbl_emb = train_data_ae(
        {"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)},
        epochs=5, seed=2026,
    )
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg) for p in plans])
    model = build_base_model(feat_cfg, model_cfg)

    emb = model.encode(**batch)
    assert emb.shape == (4, 64)
    assert torch.isfinite(emb).all()

    pred = model(**batch)
    assert pred.shape == (4,)
    assert torch.isfinite(pred).all()

    loss = torch.nn.functional.mse_loss(pred, torch.log(torch.from_numpy(actual_s)))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_model_overfits_and_ranks_different_join_plans_of_same_query() -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = _same_query_join_fixture(feat_cfg)
    w2v = train_word2vec(plans, dim=64, epochs=5, seed=2026)
    batch = collate_plans([encode_plan(p, w2v, {}, feat_cfg) for p in plans])
    model = build_base_model(feat_cfg, model_cfg)
    model.encoder.drop.p = 0.0  # overfit sanity check
    train_base_model(model, batch, actual_s, None, None, model_cfg=model_cfg, seed=2026, max_epochs_override=250)

    model.eval()
    with torch.no_grad():
        pred_s = np.exp(model(**batch).numpy())

    # Must strictly preserve latency ordering: BHJ < SMJ < SHJ < BNLJ (all 6 pairs correct!)
    order_actual = np.argsort(actual_s).tolist()
    order_pred = np.argsort(pred_s).tolist()
    assert order_pred == order_actual, f"Ranking mismatch: pred={pred_s.round(3)} vs actual={actual_s}"
    assert pred_s.max() / pred_s.min() > 5.0, f"Predictions collapsed: {pred_s.round(3)}"


def test_checkpoint_save_and_reload_exact_predictions(tmp_path: Path) -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(4, feat_cfg, seed=123)
    w2v = train_word2vec(plans, dim=64, epochs=2, seed=123)
    ae, tbl_emb = train_data_ae(
        {"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)},
        epochs=5, seed=123,
    )
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg) for p in plans])
    model = build_base_model(feat_cfg, model_cfg)
    train_base_model(model, batch, actual_s, None, None, model_cfg=model_cfg, seed=123, max_epochs_override=2)
    model.eval()
    with torch.no_grad():
        pred_before = model(**batch).numpy()

    save_artifacts(tmp_path / "ckpt", model, w2v, ae, tbl_emb, {"is_fixture": True})
    reloaded = build_base_model(feat_cfg, model_cfg)
    reloaded.load_state_dict(torch.load(tmp_path / "ckpt" / "model.pt", map_location="cpu", weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        pred_after = reloaded(**batch).numpy()
    np.testing.assert_allclose(pred_before, pred_after, atol=1e-6)
