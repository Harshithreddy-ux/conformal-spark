"""Unit tests for latency regression rule and statistical tests (T5.4)."""
from __future__ import annotations

import numpy as np

from bd04.metrics.latency import is_regression, summarize_workload_latency
from bd04.metrics.stats_tests import holm_correct, paired_wilcoxon_test


def test_regression_requires_both_ratio_and_delta() -> None:
    # 1.2s vs 1.0s => ratio 1.20 (>1.10) BUT delta 0.2s (<=1.0s) => False
    assert is_regression(1.2, 1.0) is False
    # 12.0s vs 10.0s => ratio 1.20 (>1.10) AND delta 2.0s (>1.0s) => True
    assert is_regression(12.0, 10.0) is True
    # 21.5s vs 20.0s => ratio 1.075 (<=1.10) AND delta 1.5s (>1.0s) => False
    assert is_regression(21.5, 20.0) is False


def test_workload_latency_summary() -> None:
    s = summarize_workload_latency([1.0, 2.0, 3.0, 4.0])
    assert s["total_s"] == 10.0
    assert s["median_s"] == 2.5
    assert s["p95_s"] > 3.0


def test_wilcoxon_effect_size_and_holm_monotonicity() -> None:
    a = np.array([1.0, 1.2, 0.9, 1.1, 1.3, 1.0, 0.8, 1.4, 1.1, 1.2])
    b = a + 0.8
    res = paired_wilcoxon_test(a, b, n_boot=1000, seed=2026)
    assert res["n_pairs"] == 10.0
    assert res["diff"] < 0.0
    assert res["effect_size"] == -1.0
    assert res["ci_low"] < 0.0 and res["ci_high"] < 0.0

    raw_p = np.array([res["p_value"], 0.04, 0.20])
    adj_p = holm_correct(raw_p)
    assert np.all(adj_p >= raw_p)
    assert np.all(adj_p <= 1.0)
