"""Unit tests for Conformalized Quantile Regression (CQR) and coverage metrics (T3.2)."""
from __future__ import annotations

import numpy as np

from bd04.metrics.coverage import empirical_coverage, mean_log_width
from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset


def test_cqr_exchangeable_10000_points_coverage() -> None:
    rng = np.random.default_rng(2026)
    n_cal = 5000
    n_test = 5000
    # Synthetic exchangeable homoscedastic data in log space
    y_cal = rng.normal(loc=1.0, scale=0.8, size=n_cal)
    y_test = rng.normal(loc=1.0, scale=0.8, size=n_test)

    # Deliberately miscalibrated base quantile intervals (too narrow)
    q05_cal = np.full(n_cal, 0.5)
    q50_cal = np.full(n_cal, 1.0)
    q95_cal = np.full(n_cal, 1.5)

    qhat, guarantee = fit_cqr_offset(y_cal, q05_cal, q95_cal, coverage=0.90)
    assert guarantee is True
    assert qhat > 0.0  # expands under-covering intervals

    q05_test = np.full(n_test, 0.5)
    q50_test = np.full(n_test, 1.0)
    q95_test = np.full(n_test, 1.5)
    lo_s, med_s, hi_s = apply_cqr_intervals(q05_test, q50_test, q95_test, qhat)
    actual_s = np.exp(y_test)

    cov = empirical_coverage(lo_s, hi_s, actual_s)
    assert 0.88 <= cov <= 0.92, f"Expected coverage in [0.88, 0.92], got {cov:.4f}"
    assert mean_log_width(lo_s, hi_s) > 0.0


def test_cqr_small_n5_returns_guarantee_false() -> None:
    # For coverage=0.90, ceil(0.9 * (5 + 1)) = ceil(5.4) = 6 > 5
    y = np.array([0.1, 0.2, 0.3, 0.4, 2.0])
    q05 = np.zeros(5)
    q95 = np.ones(5)
    qhat, guarantee = fit_cqr_offset(y, q05, q95, coverage=0.90)
    assert guarantee is False
    # Should equal max(E) = 2.0 - 1.0 = 1.0
    assert abs(qhat - 1.0) < 1e-9
