"""Q-error and predecessor-paper regression metrics (ARCHITECTURE.md §7)."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score


def q_error(pred_s: np.ndarray | list[float], actual_s: np.ndarray | list[float], floor_s: float = 0.001) -> np.ndarray:
    """Compute element-wise Q-error = max(p/t, t/p) with both floored at floor_s."""
    p = np.maximum(np.asarray(pred_s, dtype=np.float64), floor_s)
    t = np.maximum(np.asarray(actual_s, dtype=np.float64), floor_s)
    return np.maximum(p / t, t / p)


def abs_rel_error(pred_s: np.ndarray | list[float], actual_s: np.ndarray | list[float], floor_s: float = 0.001) -> np.ndarray:
    p = np.maximum(np.asarray(pred_s, dtype=np.float64), floor_s)
    t = np.maximum(np.asarray(actual_s, dtype=np.float64), floor_s)
    return np.abs(p - t) / t


def summarize_predictions(
    pred_s: np.ndarray | list[float],
    actual_s: np.ndarray | list[float],
    floor_s: float = 0.001,
) -> dict[str, float]:
    """Return median/P90/P99 Q-error plus RE, MSE, Pearson COR, and R² in seconds."""
    p = np.asarray(pred_s, dtype=np.float64)
    t = np.asarray(actual_s, dtype=np.float64)
    qe = q_error(p, t, floor_s=floor_s)
    re = abs_rel_error(p, t, floor_s=floor_s)
    mse = float(np.mean((p - t) ** 2))
    if len(p) >= 2 and np.std(p) > 0 and np.std(t) > 0:
        cor = float(pearsonr(p, t).statistic)
        r2 = float(r2_score(t, p))
    else:
        cor = float("nan")
        r2 = float("nan")
    return {
        "median_qerror": float(np.percentile(qe, 50, method="linear")),
        "p90_qerror": float(np.percentile(qe, 90, method="linear")),
        "p99_qerror": float(np.percentile(qe, 99, method="linear")),
        "mean_re": float(np.mean(re)),
        "mse": mse,
        "pearson_cor": cor,
        "r2": r2,
    }
