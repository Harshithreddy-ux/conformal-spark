"""Unit tests for Q-error and regression summary metrics (T2.3)."""
from __future__ import annotations

import numpy as np

from bd04.metrics.qerror import q_error, summarize_predictions


def test_q_error_symmetry_and_floor() -> None:
    qe = q_error([2.0, 0.5, 0.0001], [1.0, 1.0, 0.001], floor_s=0.001)
    np.testing.assert_allclose(qe, [2.0, 2.0, 1.0], atol=1e-9)


def test_summarize_predictions_exact_perfect() -> None:
    actual = np.array([1.0, 2.0, 4.0, 8.0])
    pred = actual.copy()
    s = summarize_predictions(pred, actual)
    assert s["median_qerror"] == 1.0
    assert s["p90_qerror"] == 1.0
    assert s["p99_qerror"] == 1.0
    assert s["mean_re"] == 0.0
    assert s["mse"] == 0.0
    assert abs(s["pearson_cor"] - 1.0) < 1e-9
    assert abs(s["r2"] - 1.0) < 1e-9
