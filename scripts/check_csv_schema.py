"""Validate result CSV headers, exact column order, and required fields (DATA_AND_SCHEMAS.md §5)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

COMMON_PREFIX = ["run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode"]

SCHEMAS: dict[str, list[str]] = {
    "exp1_base_reproduction.csv": COMMON_PREFIX + [
        "method", "dataset", "sf", "split_group", "query_uid", "plan_id",
        "hw_id", "alloc_id", "actual_s", "pred_s", "q_error", "abs_rel_error", "status",
    ],
    "exp2_uncertainty_calibration.csv": COMMON_PREFIX + [
        "method", "dataset", "sf", "split_group", "query_uid", "plan_id",
        "hw_id", "alloc_id", "actual_s", "lower_s", "median_s", "upper_s",
        "q_error", "covered", "log_width", "epistemic_std", "guarantee", "status",
    ],
    "exp3_few_shot_adaptation.csv": COMMON_PREFIX + [
        "method", "K", "rep", "dataset", "sf", "split_group", "query_uid", "plan_id",
        "actual_s", "lower_s", "median_s", "upper_s", "q_error", "covered",
        "guarantee", "calib_collect_s", "adapt_time_s", "status",
    ],
    "exp4_end_to_end_latency.csv": COMMON_PREFIX + [
        "method", "rule", "K", "rep", "hw_id", "alloc_id", "dataset", "sf",
        "split_group", "query_uid", "chosen_plan_id", "default_plan_id", "run_idx",
        "latency_s", "selection_ms", "total_s", "default_median_s", "is_regression", "status",
    ],
    "exp5_ablation_and_significance.csv": COMMON_PREFIX + [
        "row_type", "comparison", "method_a", "method_b", "rule_a", "rule_b",
        "K_a", "K_b", "dataset", "hw_id", "metric", "value_a", "value_b",
        "diff", "ci_low", "ci_high", "n_pairs", "test_name", "statistic",
        "p_value", "p_holm", "effect_size",
    ],
}


def validate_csv(path: Path) -> int:
    expected = SCHEMAS.get(path.name)
    if expected is None:
        print(f"ERROR: Unknown result CSV schema for '{path.name}'")
        return 1
    if not path.exists():
        print(f"ERROR: File not found: {path}")
        return 1
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != expected:
            print(f"ERROR: Header mismatch in {path.name}")
            print(f"  expected: {expected}")
            print(f"  actual:   {header}")
            return 1
        row_count = sum(1 for _ in reader)
    print(f"OK: {path.name} ({row_count} rows, {len(expected)} columns)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/check_csv_schema.py <csv_path>")
        raise SystemExit(1)
    raise SystemExit(validate_csv(Path(sys.argv[1])))
