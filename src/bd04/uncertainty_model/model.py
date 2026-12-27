"""Quantile head and ensemble aggregation (ARCHITECTURE.md §3).

Non-crossing quantile parameterization in log-latency space:
  (m, d_lo, d_hi) = Linear(64, 3)(emb)
  q50 = m
  q05 = m - softplus(d_lo)
  q95 = m + softplus(d_hi)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bd04.base_model.model import RAALEncoder


class QuantileHead(nn.Module):
    """Non-crossing quantile prediction head returning (q05, q50, q95) in ln(latency_s)."""

    def __init__(self, emb_dim: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(emb_dim, 3)

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.proj(emb)
        m = out[..., 0]
        d_lo = out[..., 1]
        d_hi = out[..., 2]
        q50 = m
        q05 = m - F.softplus(d_lo)
        q95 = m + F.softplus(d_hi)
        return q05, q50, q95


class QuantileCostModel(nn.Module):
    """RAALEncoder paired with a non-crossing QuantileHead."""

    def __init__(self, encoder: RAALEncoder, head: QuantileHead | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head or QuantileHead(emb_dim=encoder.emb_dim)

    def encode(
        self,
        node_sem: torch.Tensor,
        node_struct: torch.Tensor,
        node_stats: torch.Tensor,
        res: torch.Tensor,
        mask: torch.Tensor,
        root_idx: torch.Tensor,
    ) -> torch.Tensor:
        return self.encoder(node_sem, node_struct, node_stats, res, mask, root_idx)

    def forward(
        self,
        node_sem: torch.Tensor,
        node_struct: torch.Tensor,
        node_stats: torch.Tensor,
        res: torch.Tensor,
        mask: torch.Tensor,
        root_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(node_sem, node_struct, node_stats, res, mask, root_idx)
        return self.head(emb)


def aggregate_ensemble_quantiles(
    member_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate M ensemble members in log space.

    Returns (mean_q05, mean_q50, mean_q95, epistemic_std) where epistemic_std = std(q50).
    """
    if not member_preds:
        raise ValueError("member_preds must be non-empty")
    q05_stack = np.stack([np.asarray(p[0], dtype=np.float64) for p in member_preds], axis=0)
    q50_stack = np.stack([np.asarray(p[1], dtype=np.float64) for p in member_preds], axis=0)
    q95_stack = np.stack([np.asarray(p[2], dtype=np.float64) for p in member_preds], axis=0)
    return (
        np.mean(q05_stack, axis=0),
        np.mean(q50_stack, axis=0),
        np.mean(q95_stack, axis=0),
        np.std(q50_stack, axis=0),
    )
