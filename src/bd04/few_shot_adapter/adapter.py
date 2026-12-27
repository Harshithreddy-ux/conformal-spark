"""Few-shot hardware adaptation for BD-04 (ARCHITECTURE.md §4).

Supports:
  - zero_shot (K=0): frozen source ensemble + source Qhat, target res vector.
  - few_shot_affine (primary): closed-form ridge toward identity (a=0, b=1).
  - few_shot_head: per-member quantile head fine-tuning with L2-SP; encoder strictly frozen.
  - Leave-one-query-out (LOQO) conformal recalibration integrating Phase 3's CQR scores.
    For K=5 (ceil(0.9*(5+1))=6 > 5): qhat_T = max(qhat_source, max(scores)), guarantee=False.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bd04.uncertainty_model.conformal import compute_nonconformity_scores
from bd04.uncertainty_model.losses import mean_pinball_loss
from bd04.uncertainty_model.model import QuantileCostModel, aggregate_ensemble_quantiles


def compute_query_weights(query_uids: list[str]) -> np.ndarray:
    """w_i = 1 / (number of plans of that query)."""
    counts: dict[str, int] = {}
    for q in query_uids:
        counts[q] = counts.get(q, 0) + 1
    return np.array([1.0 / counts[q] for q in query_uids], dtype=np.float64)


def assert_calib_only(selected_query_uids: list[str], allowed_calib_uids: set[str]) -> None:
    """Guard against calibration leakage: fail loudly if any query_uid is not in calib_pool."""
    leaked = sorted(set(selected_query_uids) - allowed_calib_uids)
    if leaked:
        raise ValueError(f"Calibration leakage detected: non-calib_pool query_uid(s): {leaked[:5]}")


def fit_affine_ridge(
    q50_log: np.ndarray,
    y_log: np.ndarray,
    weights: np.ndarray | None = None,
    lambda_a: float = 0.1,
    lambda_b: float = 5.0,
) -> tuple[float, float]:
    """Closed-form ridge regression y = a + b * q50 shrunk toward (a=0, b=1)."""
    q = np.asarray(q50_log, dtype=np.float64)
    y = np.asarray(y_log, dtype=np.float64)
    if len(q) == 0 or len(q) != len(y):
        raise ValueError("q50_log and y_log must be non-empty and equal length")
    w = np.ones_like(q, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    s_w = float(np.sum(w))
    s_wq = float(np.sum(w * q))
    s_wq2 = float(np.sum(w * q * q))
    s_wy = float(np.sum(w * y))
    s_wqy = float(np.sum(w * q * y))

    A = np.array(
        [
            [s_w + lambda_a, s_wq],
            [s_wq, s_wq2 + lambda_b],
        ],
        dtype=np.float64,
    )
    rhs = np.array([s_wy, s_wqy + lambda_b], dtype=np.float64)
    a, b = np.linalg.solve(A, rhs)
    return float(a), float(b)


def apply_affine_transform(
    q05_log: np.ndarray,
    q50_log: np.ndarray,
    q95_log: np.ndarray,
    a: float,
    b: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift median via a + b*q50 while preserving lower/upper spread around q50."""
    q05 = np.asarray(q05_log, dtype=np.float64)
    q50 = np.asarray(q50_log, dtype=np.float64)
    q95 = np.asarray(q95_log, dtype=np.float64)
    q50_new = a + b * q50
    q05_new = q50_new - (q50 - q05)
    q95_new = q50_new + (q95 - q50)
    return q05_new, q50_new, q95_new


def _loqo_cqr_from_scores(
    per_query_max_scores: list[float],
    qhat_source: float,
    coverage: float = 0.90,
) -> tuple[float, bool]:
    """Compute target Qhat from K leave-one-query-out max nonconformity scores.

    For K >= 10 (with coverage=0.90): rank = ceil(0.90*(K+1)) <= K -> guarantee=True.
    For K = 5: rank = 6 > 5 -> max(qhat_source, max(scores)), guarantee=False.
    """
    k_count = len(per_query_max_scores)
    if k_count == 0:
        return float(qhat_source), False
    sorted_scores = np.sort(np.asarray(per_query_max_scores, dtype=np.float64))
    rank = math.ceil(coverage * (k_count + 1))
    if rank > k_count:
        return float(max(qhat_source, float(sorted_scores[-1]))), False
    return float(sorted_scores[rank - 1]), True


def adapt_few_shot_affine(
    q05_log: np.ndarray,
    q50_log: np.ndarray,
    q95_log: np.ndarray,
    y_log: np.ndarray,
    query_uids: list[str],
    qhat_source: float,
    *,
    lambda_a: float = 0.1,
    lambda_b: float = 5.0,
    coverage: float = 0.90,
) -> dict[str, Any]:
    """Fit few_shot_affine and run LOQO conformal recalibration across K calibration queries."""
    t0 = time.perf_counter()
    unique_queries = sorted(set(query_uids))
    q_arr = np.asarray(query_uids)
    weights = compute_query_weights(query_uids)

    a, b = fit_affine_ridge(q50_log, y_log, weights=weights, lambda_a=lambda_a, lambda_b=lambda_b)

    # Leave-one-query-out conformal scores (one max score per query)
    loqo_scores: list[float] = []
    for held_q in unique_queries:
        hold_mask = q_arr == held_q
        fit_mask = ~hold_mask
        if not np.any(fit_mask):
            a_k, b_k = 0.0, 1.0
        else:
            sub_uids = q_arr[fit_mask].tolist()
            sub_w = compute_query_weights(sub_uids)
            a_k, b_k = fit_affine_ridge(
                q50_log[fit_mask], y_log[fit_mask], weights=sub_w, lambda_a=lambda_a, lambda_b=lambda_b
            )
        q05_k, _, q95_k = apply_affine_transform(
            q05_log[hold_mask], q50_log[hold_mask], q95_log[hold_mask], a_k, b_k
        )
        scores_k = compute_nonconformity_scores(y_log[hold_mask], q05_k, q95_k)
        loqo_scores.append(float(np.max(scores_k)))

    qhat_t, guarantee = _loqo_cqr_from_scores(loqo_scores, qhat_source, coverage=coverage)
    adapt_time_s = time.perf_counter() - t0
    return {
        "method": "few_shot_affine",
        "a": a,
        "b": b,
        "qhat": qhat_t,
        "guarantee": guarantee,
        "calib_query_uids": unique_queries,
        "adapt_time_s": adapt_time_s,
    }


def _finetune_head_only(
    member: QuantileCostModel,
    batch: dict[str, torch.Tensor],
    y_log: torch.Tensor,
    *,
    lr: float = 1e-3,
    steps: int = 100,
    l2sp: float = 1e-2,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> QuantileCostModel:
    """Clone member, freeze encoder strictly, and fine-tune head only with L2-SP."""
    cloned = copy.deepcopy(member)
    cloned.eval()
    for p in cloned.encoder.parameters():
        p.requires_grad_(False)
    for p in cloned.head.parameters():
        p.requires_grad_(True)

    # Precompute frozen embeddings once (encoder weights never change!)
    with torch.no_grad():
        emb = cloned.encode(**batch).detach()

    source_params = [p.detach().clone() for p in cloned.head.parameters()]
    opt = torch.optim.Adam(cloned.head.parameters(), lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        q05, q50, q95 = cloned.head(emb)
        loss = mean_pinball_loss(y_log, q05, q50, q95, quantiles=quantiles)
        reg = torch.tensor(0.0, device=y_log.device)
        for p, p0 in zip(cloned.head.parameters(), source_params):
            reg = reg + torch.sum((p - p0) ** 2)
        (loss + l2sp * reg).backward()
        opt.step()

    cloned.eval()
    return cloned


def adapt_few_shot_head(
    members: list[QuantileCostModel],
    batch: dict[str, torch.Tensor],
    y_log: np.ndarray,
    query_uids: list[str],
    qhat_source: float,
    *,
    lr: float = 1e-3,
    steps: int = 100,
    l2sp: float = 1e-2,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
    coverage: float = 0.90,
) -> dict[str, Any]:
    """Fine-tune quantile heads only (encoder frozen) + LOQO conformal recalibration."""
    t0 = time.perf_counter()
    unique_queries = sorted(set(query_uids))
    q_arr = np.asarray(query_uids)
    y_t = torch.from_numpy(np.asarray(y_log, dtype=np.float32))

    # Full fit on all K calibration queries
    adapted_members = [
        _finetune_head_only(m, batch, y_t, lr=lr, steps=steps, l2sp=l2sp, quantiles=quantiles)
        for m in members
    ]

    # LOQO conformal recalibration
    loqo_scores: list[float] = []
    for held_q in unique_queries:
        hold_mask = q_arr == held_q
        fit_mask = ~hold_mask
        if not np.any(fit_mask):
            hold_idx = torch.from_numpy(np.where(hold_mask)[0])
            hold_batch = {k: v[hold_idx] for k, v in batch.items()}
            preds_k = []
            for m in members:
                m.eval()
                with torch.no_grad():
                    q05, q50, q95 = m(**hold_batch)
                    preds_k.append((q05.numpy(), q50.numpy(), q95.numpy()))
        else:
            fit_idx = torch.from_numpy(np.where(fit_mask)[0])
            hold_idx = torch.from_numpy(np.where(hold_mask)[0])
            fit_batch = {k: v[fit_idx] for k, v in batch.items()}
            hold_batch = {k: v[hold_idx] for k, v in batch.items()}
            y_fit = y_t[fit_idx]
            preds_k = []
            for m in members:
                mk = _finetune_head_only(m, fit_batch, y_fit, lr=lr, steps=steps, l2sp=l2sp, quantiles=quantiles)
                with torch.no_grad():
                    q05, q50, q95 = mk(**hold_batch)
                    preds_k.append((q05.numpy(), q50.numpy(), q95.numpy()))

        q05_k, _, q95_k, _ = aggregate_ensemble_quantiles(preds_k)
        scores_k = compute_nonconformity_scores(y_log[hold_mask], q05_k, q95_k)
        loqo_scores.append(float(np.max(scores_k)))

    qhat_t, guarantee = _loqo_cqr_from_scores(loqo_scores, qhat_source, coverage=coverage)
    adapt_time_s = time.perf_counter() - t0
    return {
        "method": "few_shot_head",
        "head_states": [m.head.state_dict() for m in adapted_members],
        "qhat": qhat_t,
        "guarantee": guarantee,
        "calib_query_uids": unique_queries,
        "adapt_time_s": adapt_time_s,
    }


def save_adapted_artifact(artifact: dict[str, Any], out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, p)
