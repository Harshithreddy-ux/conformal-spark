"""Unit tests for RAAL encoder, forward/backward pass, and checkpoint save/load (T2.2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from bd04.base_model.data_stats import train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, make_synthetic_fixture, save_artifacts, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config


def test_forward_backward_shapes_and_no_nans() -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(4, feat_cfg, seed=2026)
    w2v = train_word2vec(plans, dim=64, epochs=2, seed=2026)
    _, tbl_emb = train_data_ae(
        {"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)},
        epochs=5,
        seed=2026,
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


def test_checkpoint_save_and_reload_exact_predictions(tmp_path: Path) -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(4, feat_cfg, seed=123)
    w2v = train_word2vec(plans, dim=64, epochs=2, seed=123)
    ae, tbl_emb = train_data_ae(
        {"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)},
        epochs=5,
        seed=123,
    )
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg) for p in plans])
    model = build_base_model(feat_cfg, model_cfg)
    train_base_model(model, batch, actual_s, None, None, model_cfg=model_cfg, seed=123, max_epochs_override=2)
    model.eval()
    with torch.no_grad():
        pred_before = model(**batch).numpy()

    save_artifacts(tmp_path / "ckpt", model, w2v, ae, tbl_emb, {"is_fixture": True})
    assert (tmp_path / "ckpt" / "model.pt").exists()
    assert (tmp_path / "ckpt" / "w2v.model").exists()
    assert (tmp_path / "ckpt" / "data_ae.pt").exists()
    assert (tmp_path / "ckpt" / "meta.json").exists()

    reloaded = build_base_model(feat_cfg, model_cfg)
    reloaded.load_state_dict(torch.load(tmp_path / "ckpt" / "model.pt", map_location="cpu", weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        pred_after = reloaded(**batch).numpy()
    np.testing.assert_allclose(pred_before, pred_after, atol=1e-6)
