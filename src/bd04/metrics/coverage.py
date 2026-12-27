"""Coverage and interval width metrics (ARCHITECTURE.md §7)."""
from __future__ import annotations

import numpy as np


def is_covered(
    lower_s: np.ndarray | list[float],
    upper_s: np.ndarray | list[float],
    actual_s: np.ndarray | list[float],
) -> np.ndarray:
    lo = np.asarray(lower_s, dtype=np.float64)
    hi = np.asarray(upper_s, dtype=np.float64)
    t = np.asarray(actual_s, dtype=np.float64)
    return (lo <= t) & (t <= hi)


def empirical_coverage(
    lower_s: np.ndarray | list[float],
    upper_s: np.ndarray | list[float],
    actual_s: np.ndarray | list[float],
) -> float:
    return float(np.mean(is_covered(lower_s, upper_s, actual_s)))


def log_width(
    lower_s: np.ndarray | list[float],
    upper_s: np.ndarray | list[float],
    floor_s: float = 1e-9,
) -> np.ndarray:
    lo = np.maximum(np.asarray(lower_s, dtype=np.float64), floor_s)
    hi = np.maximum(np.asarray(upper_s, dtype=np.float64), floor_s)
    return np.log(hi / lo)


def mean_log_width(
    lower_s: np.ndarray | list[float],
    upper_s: np.ndarray | list[float],
    floor_s: float = 1e-9,
) -> float:
    return float(np.mean(log_width(lower_s, upper_s, floor_s=floor_s)))
