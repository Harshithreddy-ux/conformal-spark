"""Unit tests for risk-averse candidate plan selector (T5.1)."""
from __future__ import annotations

from bd04.risk_averse_selector.selector import select_plan


def test_median_and_upper_rules_pick_different_plans() -> None:
    candidates = [
        # Lower median, high tail risk (wide upper bound)
        {"plan_id": "plan_risky", "lower_s": 0.5, "median_s": 2.0, "upper_s": 18.0},
        # Slightly higher median, tight upper bound
        {"plan_id": "plan_safe", "lower_s": 2.0, "median_s": 3.0, "upper_s": 4.5},
    ]
    sel_med = select_plan(candidates, query_uid="tpch-sf1-q3-v0", default_plan_id="plan_risky", rule="median")
    sel_up = select_plan(candidates, query_uid="tpch-sf1-q3-v0", default_plan_id="plan_risky", rule="upper")
    assert sel_med["chosen_plan_id"] == "plan_risky"
    assert sel_up["chosen_plan_id"] == "plan_safe"
    assert sel_up["inference_ms"] >= 0.0


def test_tie_goes_to_default_plan_then_lexicographic() -> None:
    candidates = [
        {"plan_id": "aaa_nondefault", "lower_s": 1.0, "median_s": 2.0, "upper_s": 5.0},
        {"plan_id": "zzz_default", "lower_s": 1.0, "median_s": 2.0, "upper_s": 5.0},
    ]
    sel = select_plan(candidates, query_uid="tpch-sf1-q5-v0", default_plan_id="zzz_default", rule="upper")
    assert sel["chosen_plan_id"] == "zzz_default"

    # Without default matching either, pick lexicographically smallest plan_id
    sel2 = select_plan(candidates, query_uid="tpch-sf1-q5-v0", default_plan_id="other", rule="upper")
    assert sel2["chosen_plan_id"] == "aaa_nondefault"
