"""Unit tests for quantile head monotonicity, pinball loss, and ensemble aggregation (T3.1)."""
from __future__ import annotations

import numpy as np
import torch

from bd04.base_model.data_stats import train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import make_synthetic_fixture
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.uncertainty_model.losses import mean_pinball_loss, pinball_loss
from bd04.uncertainty_model.model import QuantileHead, aggregate_ensemble_quantiles
from bd04.uncertainty_model.train import build_quantile_model, train_quantile_member


def test_quantile_head_non_crossing_random_inputs() -> None:
    torch.manual_seed(0)
    head = QuantileHead(emb_dim=64)
    emb = torch.randn(128, 64) * 5.0
    q05, q50, q95 = head(emb)
    assert q05.shape == (128,)
    assert q50.shape == (128,)
    assert q95.shape == (128,)
    assert torch.all(q05 <= q50)
    assert torch.all(q50 <= q95)


def test_pinball_loss_matches_hand_values() -> None:
    # Hand check:
    # y=10, q=8 => diff=+2
    #   tau=0.9: max(0.9*2, -0.1*2) = 1.8
    #   tau=0.1: max(0.1*2, -0.9*2) = 0.2
    # y=8, q=10 => diff=-2
    #   tau=0.9: max(0.9*-2, -0.1*-2) = 0.2
    #   tau=0.1: max(0.1*-2, -0.9*-2) = 1.8
    y = torch.tensor([10.0, 8.0])
    q = torch.tensor([8.0, 10.0])
    assert torch.isclose(pinball_loss(y, q, 0.9), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(pinball_loss(y[:1], q[:1], 0.9), torch.tensor(1.8), atol=1e-6)
    assert torch.isclose(pinball_loss(y[:1], q[:1], 0.1), torch.tensor(0.2), atol=1e-6)
    assert torch.isclose(pinball_loss(y[1:], q[1:], 0.9), torch.tensor(0.2), atol=1e-6)
    assert torch.isclose(pinball_loss(y[1:], q[1:], 0.1), torch.tensor(1.8), atol=1e-6)

    mp = mean_pinball_loss(y[:1], q05=q[:1], q50=q[:1], q95=q[:1], quantiles=(0.05, 0.50, 0.95))
    expected = (0.1 + 1.0 + 1.9) / 3.0
    assert torch.isclose(mp, torch.tensor(expected), atol=1e-6)


def test_ensemble_aggregation_and_member_train_step() -> None:
    p1 = (np.array([1.0, 2.0]), np.array([2.0, 3.0]), np.array([3.0, 4.0]))
    p2 = (np.array([1.5, 2.5]), np.array([3.0, 5.0]), np.array([4.0, 6.0]))
    q05, q50, q95, epi = aggregate_ensemble_quantiles([p1, p2])
    np.testing.assert_allclose(q05, [1.25, 2.25])
    np.testing.assert_allclose(q50, [2.5, 4.0])
    np.testing.assert_allclose(q95, [3.5, 5.0])
    np.testing.assert_allclose(epi, [0.5, 1.0])

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(4, feat_cfg, seed=42)
    w2v = train_word2vec(plans, dim=64, epochs=2, seed=42)
    _, tbl_emb = train_data_ae({"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)}, epochs=5, seed=42)
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg) for p in plans])
    model = build_quantile_model(feat_cfg, model_cfg)
    info = train_quantile_member(model, batch, actual_s, None, None, model_cfg=model_cfg, seed=2026, max_epochs_override=2)
    assert info["epochs_run"] == 2
    assert np.isfinite(info["best_pinball"])
