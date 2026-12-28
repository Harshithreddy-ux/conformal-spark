"""Training loop for the quantile deep ensemble (M=5, seeds 2026..2030) — ARCHITECTURE.md §3."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bd04.base_model.model import RAALEncoder
from bd04.common.io import utc_now_iso, write_json
from bd04.common.seed import set_seed
from bd04.uncertainty_model.losses import mean_pinball_loss
from bd04.uncertainty_model.model import QuantileCostModel, QuantileHead, aggregate_ensemble_quantiles


def build_quantile_model(feat_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> QuantileCostModel:
    enc_cfg = model_cfg["encoder"]
    w2v_dim = int(model_cfg["word2vec"]["dim"])
    data_emb_dim = int(model_cfg["data_ae"]["dims"][-1])
    encoder = RAALEncoder(
        sem_dim=w2v_dim,
        op_dim=len(feat_cfg["op_vocab"]),
        max_nodes=int(feat_cfg["max_nodes"]),
        node_stats_dim=4 + data_emb_dim,
        plan_joins_dim=len(feat_cfg["join_ops"]),
        res_dim=len(feat_cfg["res_order"]),
        lstm_hidden=int(enc_cfg["lstm_hidden"]),
        attn_dim=int(enc_cfg["attn_dim"]),
        dense=(int(enc_cfg["dense"][0]), int(enc_cfg["dense"][1])),
        dropout=float(enc_cfg["dropout"]),
    )
    head = QuantileHead(emb_dim=int(enc_cfg["dense"][1]))
    return QuantileCostModel(encoder=encoder, head=head)


def _eval_pinball(
    model: QuantileCostModel,
    batch: dict[str, torch.Tensor],
    y_log: torch.Tensor,
    quantiles: tuple[float, float, float],
) -> float:
    model.eval()
    with torch.no_grad():
        q05, q50, q95 = model(**batch)
        return float(mean_pinball_loss(y_log, q05, q50, q95, quantiles=quantiles).item())


def train_quantile_member(
    model: QuantileCostModel,
    train_batch: dict[str, torch.Tensor],
    train_actual_s: np.ndarray,
    val_batch: dict[str, torch.Tensor] | None,
    val_actual_s: np.ndarray | None,
    *,
    model_cfg: dict[str, Any],
    seed: int = 2026,
    max_epochs_override: int | None = None,
    train_is_censored: np.ndarray | None = None,
    val_is_censored: np.ndarray | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a single quantile ensemble member using (censored) mean pinball loss; early stop on val pinball."""
    set_seed(seed)
    tr_cfg = model_cfg["train"]
    quantiles = tuple(float(q) for q in model_cfg["ensemble"]["quantiles"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    batch_size = int(tr_cfg["batch"])
    max_epochs = int(max_epochs_override if max_epochs_override is not None else tr_cfg["max_epochs"])
    patience = int(tr_cfg["patience"])
    grad_clip = float(tr_cfg["grad_clip"])

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    y_train_log = torch.from_numpy(np.log(np.maximum(train_actual_s, 0.001)).astype(np.float32)).to(device)
    y_val_log = (
        torch.from_numpy(np.log(np.maximum(val_actual_s, 0.001)).astype(np.float32)).to(device)
        if val_actual_s is not None
        else None
    )
    cens_tr = torch.from_numpy(np.asarray(train_is_censored, dtype=bool)).to(device) if train_is_censored is not None else None
    cens_va = torch.from_numpy(np.asarray(val_is_censored, dtype=bool)).to(device) if val_is_censored is not None else None
    n_train = y_train_log.size(0)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    epochs_run = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            mb = {k: v[idx].to(device) for k, v in train_batch.items()}
            yb = y_train_log[idx]
            cb = cens_tr[idx] if cens_tr is not None else None
            opt.zero_grad()
            q05, q50, q95 = model(**mb)
            loss = mean_pinball_loss(yb, q05, q50, q95, quantiles=quantiles, is_censored=cb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        epochs_run = epoch
        if val_batch is not None and y_val_log is not None:
            vb = {k: v.to(device) for k, v in val_batch.items()}
            model.eval()
            with torch.no_grad():
                vq05, vq50, vq95 = model(**vb)
                metric = float(mean_pinball_loss(y_val_log, vq05, vq50, vq95, quantiles=quantiles, is_censored=cens_va).item())
        else:
            tb = {k: v.to(device) for k, v in train_batch.items()}
            model.eval()
            with torch.no_grad():
                tq05, tq50, tq95 = model(**tb)
                metric = float(mean_pinball_loss(y_train_log, tq05, tq50, tq95, quantiles=quantiles, is_censored=cens_tr).item())

        if metric < best_val:
            best_val = metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if val_batch is not None and stale >= patience:
                break

    model.load_state_dict(best_state)
    return {"best_pinball": best_val, "epochs_run": epochs_run, "seed": seed}


def predict_ensemble(
    models: list[QuantileCostModel],
    batch: dict[str, torch.Tensor],
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run all ensemble members and aggregate quantiles in log space."""
    mb = {k: v.to(device) for k, v in batch.items()}
    member_preds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m in models:
        m.eval()
        with torch.no_grad():
            q05, q50, q95 = m(**mb)
            member_preds.append((q05.cpu().numpy(), q50.cpu().numpy(), q95.cpu().numpy()))
    return aggregate_ensemble_quantiles(member_preds)


def save_ensemble_member(out_dir: Path, model: QuantileCostModel, meta: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    write_json(out_dir / "meta.json", {**meta, "saved_at_utc": utc_now_iso()})
