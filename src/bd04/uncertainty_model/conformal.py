"""Conformalized Quantile Regression (CQR) calibration (ARCHITECTURE.md §3).

Nonconformity score (in log space):
  E_i = max(q05_i - y_i, y_i - q95_i)
  Qhat = ceil(coverage * (n + 1))-th smallest E_i
  If ceil(coverage * (n + 1)) > n, use max(E) and set guarantee=False.

Intervals in seconds:
  lower_s  = exp(q05 - Qhat)
  median_s = exp(q50)
  upper_s  = exp(q95 + Qhat)
"""
from __future__ import annotations

import math

import numpy as np


def compute_nonconformity_scores(
    y_log: np.ndarray | list[float],
    q05_log: np.ndarray | list[float],
    q95_log: np.ndarray | list[float],
) -> np.ndarray:
    y = np.asarray(y_log, dtype=np.float64)
    q05 = np.asarray(q05_log, dtype=np.float64)
    q95 = np.asarray(q95_log, dtype=np.float64)
    return np.maximum(q05 - y, y - q95)


def fit_cqr_offset(
    y_log: np.ndarray | list[float],
    q05_log: np.ndarray | list[float],
    q95_log: np.ndarray | list[float],
    coverage: float = 0.90,
) -> tuple[float, bool]:
    """Fit conformal offset Qhat on calibration data in log space.

    Returns (qhat, guarantee).
    """
    scores = compute_nonconformity_scores(y_log, q05_log, q95_log)
    n = len(scores)
    if n == 0:
        raise ValueError("Cannot fit CQR offset on empty calibration set")
    rank = math.ceil(coverage * (n + 1))
    sorted_scores = np.sort(scores)
    if rank > n:
        return float(sorted_scores[-1]), False
    return float(sorted_scores[rank - 1]), True


def apply_cqr_intervals(
    q05_log: np.ndarray | list[float],
    q50_log: np.ndarray | list[float],
    q95_log: np.ndarray | list[float],
    qhat: float,
    clip_range: tuple[float, float] = (-10.0, 12.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply conformal offset in log space and exponentiate to seconds."""
    q05 = np.asarray(q05_log, dtype=np.float64)
    q50 = np.asarray(q50_log, dtype=np.float64)
    q95 = np.asarray(q95_log, dtype=np.float64)
    lo_c, hi_c = clip_range
    lower_s = np.exp(np.clip(q05 - qhat, lo_c, hi_c))
    median_s = np.exp(np.clip(q50, lo_c, hi_c))
    upper_s = np.exp(np.clip(q95 + qhat, lo_c, hi_c))
    return lower_s, median_s, upper_s


def join_complexity_group(plan: dict) -> str:
    """Bucket a plan into a Mondrian group by join operator count: j0, j1_2, or j3p."""
    n_joins = sum(1 for n in plan.get("nodes", []) if "Join" in str(n.get("op", "")))
    if n_joins == 0:
        return "j0"
    if n_joins <= 2:
        return "j1_2"
    return "j3p"


def fit_mondrian_cqr_offsets(
    y_log: np.ndarray | list[float],
    q05_log: np.ndarray | list[float],
    q95_log: np.ndarray | list[float],
    groups: list[str],
    *,
    coverage: float = 0.90,
    min_group_size: int = 10,
) -> tuple[dict[str, tuple[float, bool]], tuple[float, bool]]:
    """Fit per-group (Mondrian) CQR offsets with fallback to global offset for small groups."""
    y = np.asarray(y_log, dtype=np.float64)
    q05 = np.asarray(q05_log, dtype=np.float64)
    q95 = np.asarray(q95_log, dtype=np.float64)
    if len(groups) != len(y):
        raise ValueError(f"groups length ({len(groups)}) != y length ({len(y)})")

    global_qhat, global_g = fit_cqr_offset(y, q05, q95, coverage=coverage)
    group_map: dict[str, tuple[float, bool]] = {}
    arr_g = np.asarray(groups, dtype=object)
    for g_val in sorted(set(groups)):
        mask = arr_g == g_val
        if int(mask.sum()) < min_group_size:
            group_map[g_val] = (global_qhat, False)
        else:
            gq, gg = fit_cqr_offset(y[mask], q05[mask], q95[mask], coverage=coverage)
            group_map[g_val] = (gq, gg)
    return group_map, (global_qhat, global_g)


def apply_mondrian_cqr_intervals(
    q05_log: np.ndarray | list[float],
    q50_log: np.ndarray | list[float],
    q95_log: np.ndarray | list[float],
    groups: list[str],
    group_offsets: dict[str, tuple[float, bool]],
    global_offset: tuple[float, bool],
    clip_range: tuple[float, float] = (-10.0, 12.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[bool]]:
    """Apply per-group CQR offsets (falling back to global offset for unseen groups)."""
    q05 = np.asarray(q05_log, dtype=np.float64)
    q50 = np.asarray(q50_log, dtype=np.float64)
    q95 = np.asarray(q95_log, dtype=np.float64)
    qhats = np.array([group_offsets.get(g, global_offset)[0] for g in groups], dtype=np.float64)
    guarantees = [bool(group_offsets.get(g, (global_offset[0], False))[1]) for g in groups]
    lo_c, hi_c = clip_range
    lower_s = np.exp(np.clip(q05 - qhats, lo_c, hi_c))
    median_s = np.exp(np.clip(q50, lo_c, hi_c))
    upper_s = np.exp(np.clip(q95 + qhats, lo_c, hi_c))
    return lower_s, median_s, upper_s, guarantees


def equal_coverage_mean_log_width(
    y_actual_s: np.ndarray | list[float],
    q05_log: np.ndarray | list[float],
    q50_log: np.ndarray | list[float],
    q95_log: np.ndarray | list[float],
    *,
    target_coverage: float = 0.90,
) -> dict[str, float]:
    """Find the exact additive conformal shift matching target_coverage (diagnostic only!) to compare widths."""
    y_log = np.log(np.maximum(np.asarray(y_actual_s, dtype=np.float64), 0.001))
    scores = compute_nonconformity_scores(y_log, q05_log, q95_log)
    q_shift = float(np.quantile(scores, target_coverage, method="higher"))
    lo_s, _, hi_s = apply_cqr_intervals(q05_log, q50_log, q95_log, q_shift)
    cov = float(np.mean((lo_s <= np.asarray(y_actual_s, dtype=np.float64)) & (np.asarray(y_actual_s, dtype=np.float64) <= hi_s)))
    mlw = float(np.mean(np.log(np.maximum(hi_s, 1e-12) / np.maximum(lo_s, 1e-12))))
    return {"shift_log": q_shift, "achieved_coverage": cov, "mean_log_width": mlw}
