"""Pinball (quantile) loss functions for uncertainty modeling (ARCHITECTURE.md §3)."""
from __future__ import annotations

import torch


def pinball_loss(
    y: torch.Tensor,
    q: torch.Tensor,
    tau: float,
    is_censored: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute mean pinball loss: L_tau(y, q) = max(tau * (y - q), (tau - 1) * (y - q)).

    For timeout-censored lower bounds (is_censored=True), only under-prediction
    (y - q > 0) is penalized so timeouts never pull predictions downward.
    """
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    diff = y - q
    loss = torch.maximum(tau * diff, (tau - 1.0) * diff)
    if is_censored is not None:
        cens_loss = tau * torch.clamp(diff, min=0.0)
        loss = torch.where(is_censored, cens_loss, loss)
    return loss.mean()


def mean_pinball_loss(
    y: torch.Tensor,
    q05: torch.Tensor,
    q50: torch.Tensor,
    q95: torch.Tensor,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
    is_censored: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean pinball loss averaged equally over (tau_lo, tau_mid, tau_hi)."""
    tau_lo, tau_mid, tau_hi = quantiles
    l_lo = pinball_loss(y, q05, tau_lo, is_censored=is_censored)
    l_mid = pinball_loss(y, q50, tau_mid, is_censored=is_censored)
    l_hi = pinball_loss(y, q95, tau_hi, is_censored=is_censored)
    return (l_lo + l_mid + l_hi) / 3.0
