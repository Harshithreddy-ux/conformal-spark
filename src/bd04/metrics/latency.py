"""End-to-end latency and regression metrics (ARCHITECTURE.md §7, DATA_AND_SCHEMAS.md §5)."""
from __future__ import annotations

import numpy as np
import pandas as pd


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


def apply_per_query_regression_flags(
    df: pd.DataFrame,
    *,
    ratio: float = 1.10,
    min_delta_s: float = 1.0,
) -> pd.DataFrame:
    """Post-pass filling `default_median_s` and `is_regression` from per-query medians.

    Follows DATA_AND_SCHEMAS.md §5:
      - `default_median_s` = median `latency_s` of the default plan (`catalyst_aqe`) per `(hw_id, query_uid)`.
      - `is_regression` is evaluated on the **per-query median** `latency_s` of each
        `(hw_id, method, rule, K, rep, query_uid)` against `default_median_s`, and is
        always False when `chosen_plan_id == default_plan_id` (so a single noisy run
        spike on `catalyst_aqe` can never trigger a false regression).
    """
    out = df.copy()
    if out.empty:
        return out

    key_cols = ["hw_id", "method", "rule", "K", "rep", "query_uid"]
    # Compute default median latency per (hw_id, query_uid)
    cat = out[out["method"] == "catalyst_aqe"]
    if not cat.empty:
        dflt_map = cat.groupby(["hw_id", "query_uid"])["latency_s"].median().to_dict()
        out["default_median_s"] = [
            float(dflt_map.get((hw, q), dm))
            for hw, q, dm in zip(out["hw_id"], out["query_uid"], out["default_median_s"])
        ]

    # Per-query median latency per method configuration
    q_med = out.groupby(key_cols)["latency_s"].median().rename("_q_med_s")
    out = out.merge(q_med, on=key_cols, how="left")
    reg_flag = (
        (out["chosen_plan_id"].astype(str) != out["default_plan_id"].astype(str))
        & (out["_q_med_s"] > ratio * out["default_median_s"])
        & ((out["_q_med_s"] - out["default_median_s"]) > min_delta_s)
    )
    out["is_regression"] = reg_flag.astype(bool)
    out = out.drop(columns=["_q_med_s"])
    return out


def count_failed_selections(df: pd.DataFrame) -> int:
    """Count unique `(hw_id, method, rule, K, rep, query_uid)` selections whose status is 'failed'."""
    if df.empty:
        return 0
    key_cols = ["hw_id", "method", "rule", "K", "rep", "query_uid"]
    failed = df[df["status"] == "failed"]
    if failed.empty:
        return 0
    return int(failed[key_cols].drop_duplicates().shape[0])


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
