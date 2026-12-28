"""Unit tests for failed-plan exclusion, censored timeout handling, and missing-stats diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from bd04.base_model.train import censored_mse_loss
from bd04.plan_extractor.labels import aggregate_plan_labels, summarize_missing_stats
from bd04.uncertainty_model.losses import pinball_loss


def test_failed_excluded_from_training_but_kept_in_eval() -> None:
    runs = pd.DataFrame([
        {"query_uid": "q1", "plan_id": "ok_p", "hw_id": "source", "alloc_id": "S1", "run_idx": 0, "latency_s": 1.0, "status": "ok", "run_mode": "docker"},
        {"query_uid": "q1", "plan_id": "ok_p", "hw_id": "source", "alloc_id": "S1", "run_idx": 1, "latency_s": 1.2, "status": "ok", "run_mode": "docker"},
        {"query_uid": "q1", "plan_id": "fail_p", "hw_id": "source", "alloc_id": "S1", "run_idx": 0, "latency_s": 2.4, "status": "failed", "run_mode": "docker"},
        # Timeout mixed with faster ok runs must stay as censored lower bound (60s), NOT median!
        {"query_uid": "q9", "plan_id": "to_p", "hw_id": "source", "alloc_id": "S1", "run_idx": 0, "latency_s": 20.0, "status": "ok", "run_mode": "docker"},
        {"query_uid": "q9", "plan_id": "to_p", "hw_id": "source", "alloc_id": "S1", "run_idx": 1, "latency_s": 60.0, "status": "timeout", "run_mode": "docker"},
        {"query_uid": "q9", "plan_id": "to_p", "hw_id": "source", "alloc_id": "S1", "run_idx": 2, "latency_s": 25.0, "status": "ok", "run_mode": "docker"},
    ])
    lbl = aggregate_plan_labels(runs, timeout_s_by_hw={"source": 60.0}).set_index("plan_id")

    # Failed plan excluded from training & calibration, kept in eval
    assert bool(lbl.loc["fail_p", "train_eligible"]) is False
    assert bool(lbl.loc["fail_p", "calib_eligible"]) is False
    assert bool(lbl.loc["fail_p", "eval_eligible"]) is True

    # Timeout plan kept as censored lower bound = 60.0, NOT dropped from calibration!
    assert lbl.loc["to_p", "status"] == "timeout"
    assert float(lbl.loc["to_p", "actual_s"]) == 60.0
    assert bool(lbl.loc["to_p", "is_censored"]) is True
    assert bool(lbl.loc["to_p", "calib_eligible"]) is True
    assert bool(lbl.loc["to_p", "eval_eligible"]) is True


def test_censored_losses_do_not_penalize_above_lower_bound() -> None:
    y = torch.tensor([3.0])
    is_cens = torch.tensor([True])
    # Prediction >= lower bound -> ZERO loss!
    assert float(censored_mse_loss(torch.tensor([4.0]), y, is_cens).item()) == 0.0
    assert float(pinball_loss(y, torch.tensor([4.0]), 0.5, is_censored=is_cens).item()) == 0.0
    # Prediction < lower bound -> positive penalty!
    assert float(censored_mse_loss(torch.tensor([2.0]), y, is_cens).item()) == 1.0
    assert float(pinball_loss(y, torch.tensor([2.0]), 0.5, is_censored=is_cens).item()) == 0.5


def test_summarize_missing_stats() -> None:
    plans = [{
        "nodes": [
            {"op": "FileScan", "est_rows": 100.0, "est_bytes": 1000.0},
            {"op": "SortMergeJoin", "est_rows": -1.0, "est_bytes": -1.0},
        ]
    }]
    s = summarize_missing_stats(plans)
    assert s["total_nodes"] == 2
    assert s["missing_est_rows"] == 1
    assert s["join_nodes"] == 1
    assert s["join_missing_est_rows_pct"] == 100.0
