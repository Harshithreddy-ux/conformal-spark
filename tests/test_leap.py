"""Unit tests for LEAP-style pairwise comparator (T5.2)."""
from __future__ import annotations

import numpy as np
import torch

from bd04.base_model.data_stats import train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import make_synthetic_fixture
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.leap_comparator.train import build_leap_model, build_pairs, train_leap_model


def test_leap_antisymmetric_preference_and_pairwise_accuracy() -> None:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    plans, actual_s = make_synthetic_fixture(6, feat_cfg, seed=11)
    # Place pairs in the same query_uid so build_pairs produces comparisons
    q_uids = ["tpch-sf1-q3-v0"] * 6
    actual_s = np.array([1.0, 2.0, 4.0, 8.0, 1.02, 5.0], dtype=np.float32)

    ii, jj, yy = build_pairs(q_uids, actual_s, min_rel_gap=0.05)
    assert len(ii) > 0
    # Pair (0, 4) has 2% gap (< 5%) and must be excluded
    assert not any((a == 0 and b == 4) or (a == 4 and b == 0) for a, b in zip(ii, jj))

    w2v = train_word2vec(plans, dim=64, epochs=2, seed=11)
    _, tbl_emb = train_data_ae({"orders": np.ones(32, dtype=np.float32), "lineitem": np.zeros(32, dtype=np.float32)}, epochs=5, seed=11)
    batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg) for p in plans])
    model = build_leap_model(feat_cfg, model_cfg)
    info = train_leap_model(model, batch, q_uids, actual_s, model_cfg=model_cfg, seed=11, max_epochs_override=3)
    assert np.isfinite(info["pairwise_acc"])
    assert 0.0 <= info["pairwise_acc"] <= 1.0

    with torch.no_grad():
        s = model(**batch)
        pref_ij = model.preference_logit(s[0], s[1])
        pref_ji = model.preference_logit(s[1], s[0])
        assert torch.isclose(pref_ij, -pref_ji, atol=1e-7)
