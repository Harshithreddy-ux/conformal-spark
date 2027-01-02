"""MC-Dropout uncertainty baseline (Stage 4 guide addition).

Keeps dropout layers active at inference time for T stochastic forward passes
over a single trained BaseCostModel, producing log-space quantiles [q05, q50, q95]
and predictive std (epistemic_std) compatible with CQR and equal-coverage comparison.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from bd04.base_model.model import BaseCostModel


def _enable_dropout_only(model: nn.Module) -> None:
    """Keep BatchNorm/etc. in eval mode while enabling Dropout layers."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            mod.train()


def predict_mc_dropout(
    model: BaseCostModel,
    batch: dict[str, torch.Tensor],
    *,
    n_passes: int = 30,
    seed: int = 2026,
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (q05, q50, q95, std) in log seconds over T stochastic dropout passes."""
    if n_passes < 2:
        raise ValueError(f"n_passes must be >= 2, got {n_passes}")
    if model.encoder.drop.p <= 0.0:
        raise ValueError("MC-Dropout requires encoder dropout probability > 0")

    mb = {k: v.to(device) for k, v in batch.items()}
    _enable_dropout_only(model)
    cpu_state = torch.get_rng_state()
    torch.manual_seed(seed)
    samples: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for _ in range(n_passes):
                out = model(**mb).detach().cpu().numpy().astype(np.float64)
                samples.append(out)
    finally:
        torch.set_rng_state(cpu_state)
        model.eval()

    arr = np.stack(samples, axis=0)  # [T, B]
    q05 = np.quantile(arr, quantiles[0], axis=0)
    q50 = np.quantile(arr, quantiles[1], axis=0)
    q95 = np.quantile(arr, quantiles[2], axis=0)
    std = np.std(arr, axis=0, ddof=1)
    return q05, q50, q95, std
