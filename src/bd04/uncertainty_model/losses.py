"""Pinball (quantile) loss functions for uncertainty modeling (ARCHITECTURE.md §3)."""
from __future__ import annotations

import torch


def pinball_loss(y: torch.Tensor, q: torch.Tensor, tau: float) -> torch.Tensor:
    """Compute mean pinball loss: L_tau(y, q) = max(tau * (y - q), (tau - 1) * (y - q))."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    diff = y - q
    return torch.maximum(tau * diff, (tau - 1.0) * diff).mean()


def mean_pinball_loss(
    y: torch.Tensor,
    q05: torch.Tensor,
    q50: torch.Tensor,
    q95: torch.Tensor,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> torch.Tensor:
    """Mean pinball loss averaged equally over (tau_lo, tau_mid, tau_hi)."""
    tau_lo, tau_mid, tau_hi = quantiles
    l_lo = pinball_loss(y, q05, tau_lo)
    l_mid = pinball_loss(y, q50, tau_mid)
    l_hi = pinball_loss(y, q95, tau_hi)
    return (l_lo + l_mid + l_hi) / 3.0
