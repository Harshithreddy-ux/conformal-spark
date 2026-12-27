"""Risk-averse candidate plan selector (ARCHITECTURE.md §5).

Rules:
  - rule='upper':  argmin upper_s
  - rule='median': argmin median_s
Tie-breaking:
  - default plan first, then lexicographic plan_id.
"""
from __future__ import annotations

import time
from typing import Any


def select_plan(
    candidates: list[dict[str, Any]],
    *,
    query_uid: str,
    default_plan_id: str,
    rule: str = "upper",
) -> dict[str, Any]:
    """Select one candidate plan and return the selector JSON record."""
    if rule not in {"upper", "median"}:
        raise ValueError(f"Unknown rule '{rule}'; expected 'upper' or 'median'")
    if not candidates:
        raise ValueError(f"No candidate plans provided for query_uid='{query_uid}'")

    t0 = time.perf_counter()
    score_key = "upper_s" if rule == "upper" else "median_s"

    def _sort_key(c: dict[str, Any]) -> tuple[float, int, str]:
        score = float(c[score_key])
        is_not_default = 0 if str(c["plan_id"]) == default_plan_id else 1
        return (score, is_not_default, str(c["plan_id"]))

    chosen = min(candidates, key=_sort_key)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "query_uid": query_uid,
        "chosen_plan_id": str(chosen["plan_id"]),
        "rule": rule,
        "lower_s": float(chosen["lower_s"]),
        "median_s": float(chosen["median_s"]),
        "upper_s": float(chosen["upper_s"]),
        "default_plan_id": default_plan_id,
        "inference_ms": float(inference_ms),
    }
