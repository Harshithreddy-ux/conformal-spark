"""Unit tests for latency regression post-pass, failure counting, and statistical tests (T5.4 + audit fix)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from bd04.metrics.latency import (
    apply_per_query_regression_flags,
    count_failed_selections,
    is_regression,
    summarize_workload_latency,
)
from bd04.metrics.stats_tests import holm_correct, paired_wilcoxon_test


def test_regression_requires_both_ratio_and_delta() -> None:
    assert is_regression(1.2, 1.0) is False
    assert is_regression(12.0, 10.0) is True
    assert is_regression(21.5, 20.0) is False


def test_catalyst_aqe_noisy_spike_is_never_a_regression() -> None:
    """Reproduces the q21 audit bug: run 2 spiked to 8.17s while median is 3.66s."""
    rows = [
        # catalyst_aqe (default plan) with one huge noisy spike
        {"hw_id": "target", "method": "catalyst_aqe", "rule": "default", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q21-v0", "chosen_plan_id": "def_pid", "default_plan_id": "def_pid", "run_idx": 0, "latency_s": 3.53, "default_median_s": 0.0, "is_regression": False, "status": "ok"},
        {"hw_id": "target", "method": "catalyst_aqe", "rule": "default", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q21-v0", "chosen_plan_id": "def_pid", "default_plan_id": "def_pid", "run_idx": 1, "latency_s": 3.66, "default_median_s": 0.0, "is_regression": False, "status": "ok"},
        {"hw_id": "target", "method": "catalyst_aqe", "rule": "default", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q21-v0", "chosen_plan_id": "def_pid", "default_plan_id": "def_pid", "run_idx": 2, "latency_s": 8.17, "default_median_s": 0.0, "is_regression": False, "status": "ok"},
        # Another method picking a genuinely slow plan (median 9.0s vs 3.66s)
        {"hw_id": "target", "method": "li2024", "rule": "median", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q21-v0", "chosen_plan_id": "slow_pid", "default_plan_id": "def_pid", "run_idx": 0, "latency_s": 8.90, "default_median_s": 0.0, "is_regression": False, "status": "ok"},
        {"hw_id": "target", "method": "li2024", "rule": "median", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q21-v0", "chosen_plan_id": "slow_pid", "default_plan_id": "def_pid", "run_idx": 1, "latency_s": 9.00, "default_median_s": 0.0, "is_regression": False, "status": "ok"},
        {"hw_id": "target", "method": "li2024", "rule": "median", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q21-v0", "chosen_plan_id": "slow_pid", "default_plan_id": "def_pid", "run_idx": 2, "latency_s": 9.20, "default_median_s": 0.0, "is_regression": False, "status": "ok"},
        # A method selecting a failed plan
        {"hw_id": "target", "method": "bad_sel", "rule": "median", "K": 0, "rep": 0, "query_uid": "tpch-sf1-q5-v0", "chosen_plan_id": "oom_pid", "default_plan_id": "def5_pid", "run_idx": 0, "latency_s": 2.40, "default_median_s": 1.50, "is_regression": False, "status": "failed"},
    ]
    df = apply_per_query_regression_flags(pd.DataFrame(rows), ratio=1.10, min_delta_s=1.0)
    assert bool(df[df["method"] == "catalyst_aqe"]["is_regression"].any()) is False
    assert bool(df[df["method"] == "li2024"]["is_regression"].all()) is True
    assert count_failed_selections(df) == 1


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
