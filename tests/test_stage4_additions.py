"""Unit tests for Stage 4 additions: MC-dropout, Mondrian CQR, structural zero-shot baseline."""
from __future__ import annotations

import numpy as np

from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, make_synthetic_fixture
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.uncertainty_model.conformal import (
    apply_mondrian_cqr_intervals,
    equal_coverage_mean_log_width,
    fit_mondrian_cqr_offsets,
    join_complexity_group,
)
from bd04.uncertainty_model.mc_dropout import predict_mc_dropout
from bd04.uncertainty_model.zero_shot_baseline import ZeroShotQuantileBaseline, extract_structural_features


def test_mc_dropout_produces_nonzero_spread_and_restores_eval() -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, _ = make_synthetic_fixture(6, feat_cfg, seed=11)
    w2v = train_word2vec(plans, dim=64, window=5, min_count=1, epochs=3, seed=11)
    tbl_emb = {"orders": np.zeros(8, dtype=np.float32), "lineitem": np.zeros(8, dtype=np.float32)}
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=64) for p in plans])
    model = build_base_model(feat_cfg, model_cfg)
    assert model.encoder.drop.p > 0.0
    q05, q50, q95, std = predict_mc_dropout(model, batch, n_passes=15, seed=2026)
    assert q05.shape == q50.shape == q95.shape == std.shape == (6,)
    assert np.all(q05 <= q50) and np.all(q50 <= q95)
    assert float(np.mean(std)) > 0.0
    assert model.training is False and model.encoder.drop.training is False


def test_mondrian_cqr_and_equal_coverage_width() -> None:
    rng = np.random.default_rng(7)
    groups = ["j0"] * 12 + ["j1_2"] * 12 + ["j3p"] * 3  # j3p triggers small-group fallback
    q50 = np.zeros(len(groups))
    q05 = q50 - 0.5
    q95 = q50 + 0.5
    y = np.concatenate([
        rng.normal(0, 0.2, 12),
        rng.normal(0, 1.5, 12),
        rng.normal(0, 0.4, 3),
    ])
    gmap, glob = fit_mondrian_cqr_offsets(y, q05, q95, groups, coverage=0.90, min_group_size=10)
    assert gmap["j3p"][0] == glob[0] and gmap["j3p"][1] is False
    assert gmap["j1_2"][0] > gmap["j0"][0]
    lo, med, hi, guar = apply_mondrian_cqr_intervals(q05, q50, q95, groups, gmap, glob)
    assert len(lo) == len(med) == len(hi) == len(guar) == len(groups)
    assert np.all(lo <= med) and np.all(med <= hi)

    eq = equal_coverage_mean_log_width(np.exp(y), q05, q50, q95, target_coverage=0.90)
    assert eq["achieved_coverage"] >= 0.90
    assert eq["mean_log_width"] > 0.0

    assert join_complexity_group({"nodes": [{"op": "FileScan"}]}) == "j0"
    assert join_complexity_group({"nodes": [{"op": "SortMergeJoin"}]}) == "j1_2"
    assert join_complexity_group({"nodes": [{"op": "BroadcastHashJoin"}] * 3}) == "j3p"


def test_zero_shot_structural_baseline_fits_and_predicts_non_crossing() -> None:
    feat_cfg = config.load("configs/features.yaml")
    plans, actual_s = make_synthetic_fixture(24, feat_cfg, seed=13)
    X = extract_structural_features(plans, feat_cfg)
    assert X.shape == (24, 12 + len(feat_cfg["op_vocab"]) + len(feat_cfg["join_ops"]))
    m = ZeroShotQuantileBaseline(seed=2026).fit(X[:18], actual_s[:18])
    q05, q50, q95 = m.predict(X[18:])
    assert q05.shape == q50.shape == q95.shape == (6,)
    assert np.all(q05 <= q50) and np.all(q50 <= q95)
