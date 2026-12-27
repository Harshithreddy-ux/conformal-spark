"""Unit tests for few-shot adaptation, frozen encoder guarantee, LOQO K=5 fallback, and leakage guard (T4.1)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from bd04.base_model.data_stats import train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import make_synthetic_fixture
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.few_shot_adapter.adapter import (
    adapt_few_shot_affine,
    adapt_few_shot_head,
    assert_calib_only,
    fit_affine_ridge,
)
from bd04.uncertainty_model.train import build_quantile_model


def test_affine_recovers_known_a_b_with_zero_regularization() -> None:
    rng = np.random.default_rng(2026)
    q50 = rng.normal(loc=1.0, scale=1.5, size=200)
    true_a, true_b = 0.75, 1.35
    y = true_a + true_b * q50 + rng.normal(loc=0.0, scale=0.02, size=200)
    a, b = fit_affine_ridge(q50, y, weights=None, lambda_a=0.0, lambda_b=0.0)
    assert abs(a - true_a) < 0.05, f"Expected a≈{true_a}, got {a}"
    assert abs(b - true_b) < 0.05, f"Expected b≈{true_b}, got {b}"


def test_loqo_k5_fallback_and_k10_guarantee() -> None:
    rng = np.random.default_rng(7)
    # K = 5 queries, 2 plans each
    uids_5 = [f"tpch-sf1-q{i}-v0" for i in range(1, 6) for _ in range(2)]
    q50_5 = rng.normal(1.0, 0.5, size=10)
    y_5 = q50_5 + 0.5
    res_5 = adapt_few_shot_affine(q50_5 - 0.1, q50_5, q50_5 + 0.1, y_5, uids_5, qhat_source=0.2)
    assert res_5["guarantee"] is False
    assert res_5["qhat"] >= 0.2

    # K = 10 queries, 2 plans each -> ceil(0.9 * 11) = 10 <= 10 -> guarantee=True
    uids_10 = [f"tpch-sf1-q{i}-v0" for i in range(1, 11) for _ in range(2)]
    q50_10 = rng.normal(1.0, 0.5, size=20)
    y_10 = q50_10 + 0.3
    res_10 = adapt_few_shot_affine(q50_10 - 0.1, q50_10, q50_10 + 0.1, y_10, uids_10, qhat_source=0.2)
    assert res_10["guarantee"] is True


def test_few_shot_head_keeps_encoder_weights_byte_identical() -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(6, feat_cfg, seed=99)
    w2v = train_word2vec(plans, dim=64, epochs=2, seed=99)
    _, tbl_emb = train_data_ae({"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)}, epochs=5, seed=99)
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg) for p in plans])

    member = build_quantile_model(feat_cfg, model_cfg)
    enc_before = {k: v.detach().clone() for k, v in member.encoder.state_dict().items()}
    head_before = {k: v.detach().clone() for k, v in member.head.state_dict().items()}

    uids = [f"tpch-sf1-q{i}-v0" for i in range(1, 7)]
    y_log = np.log(actual_s)
    art = adapt_few_shot_head([member], batch, y_log, uids, qhat_source=0.1, steps=5)

    # Original member encoder weights MUST be byte-identical
    for k, v in member.encoder.state_dict().items():
        assert torch.equal(v, enc_before[k]), f"Encoder param {k} changed!"
    # Original member head weights MUST be unchanged (cloned), adapted head should differ
    for k, v in member.head.state_dict().items():
        assert torch.equal(v, head_before[k])
    assert any(not torch.equal(art["head_states"][0][k], head_before[k]) for k in head_before)
    assert art["guarantee"] is False  # K=6 -> ceil(0.9*7)=7 > 6


def test_assert_calib_only_rejects_leakage() -> None:
    allowed = {"tpch-sf1-q1-v0", "tpch-sf1-q2-v0"}
    assert_calib_only(["tpch-sf1-q1-v0"], allowed)
    with pytest.raises(ValueError, match="leakage"):
        assert_calib_only(["tpch-sf1-q1-v0", "tpch-sf1-q99-v0"], allowed)
