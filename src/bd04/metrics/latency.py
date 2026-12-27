"""End-to-end latency and regression metrics (ARCHITECTURE.md §7)."""
from __future__ import annotations

import numpy as np


def is_regression(
    latency_s: float | np.ndarray,
    default_s: float | np.ndarray,
    ratio: float = 1.10,
    min_delta_s: float = 1.0,
) -> bool | np.ndarray:
    """Regression iff latency > ratio * default AND (latency - default) > min_delta_s."""
    lat = np.asarray(latency_s, dtype=np.float64)
    dflt = np.asarray(default_s, dtype=np.float64)
    out = (lat > ratio * dflt) & ((lat - dflt) > min_delta_s)
    if np.ndim(latency_s) == 0 and np.ndim(default_s) == 0:
        return bool(out)
    return out


def summarize_workload_latency(totals_s: np.ndarray | list[float]) -> dict[str, float]:
    """Return workload total, median, and p95 latency across variant-0 test queries."""
    arr = np.asarray(totals_s, dtype=np.float64)
    if len(arr) == 0:
        return {"total_s": 0.0, "median_s": float("nan"), "p95_s": float("nan")}
    return {
        "total_s": float(np.sum(arr)),
        "median_s": float(np.percentile(arr, 50, method="linear")),
        "p95_s": float(np.percentile(arr, 95, method="linear")),
    }
