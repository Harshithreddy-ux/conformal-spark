"""Training and target head-adaptation for the LEAP-style comparator (ARCHITECTURE.md §6)."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bd04.base_model.model import RAALEncoder
from bd04.common.seed import set_seed
from bd04.leap_comparator.model import LEAPStyleComparator, PairwiseScoreHead


def build_leap_model(feat_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> LEAPStyleComparator:
    enc_cfg = model_cfg["encoder"]
    leap_cfg = model_cfg["leap"]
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
    h = leap_cfg["hidden"]
    head = PairwiseScoreHead(emb_dim=int(enc_cfg["dense"][1]), hidden=(int(h[0]), int(h[1])))
    return LEAPStyleComparator(encoder=encoder, head=head)


def build_pairs(
    query_uids: list[str],
    latencies_s: np.ndarray,
    min_rel_gap: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (idx_i, idx_j, y_ij) for same-query plan pairs differing by > min_rel_gap.

    y_ij = 1.0 if latencies_s[i] > latencies_s[j], else 0.0.
    """
    lat = np.asarray(latencies_s, dtype=np.float64)
    by_q: dict[str, list[int]] = {}
    for idx, q in enumerate(query_uids):
        by_q.setdefault(q, []).append(idx)

    ii: list[int] = []
    jj: list[int] = []
    yy: list[float] = []
    for _, indices in by_q.items():
        for a_pos in range(len(indices)):
            for b_pos in range(a_pos + 1, len(indices)):
                i, j = indices[a_pos], indices[b_pos]
                lo = min(lat[i], lat[j])
                hi = max(lat[i], lat[j])
                if lo > 0 and (hi - lo) / lo > min_rel_gap:
                    ii.append(i)
                    jj.append(j)
                    yy.append(1.0 if lat[i] > lat[j] else 0.0)
    return (
        np.asarray(ii, dtype=np.int64),
        np.asarray(jj, dtype=np.int64),
        np.asarray(yy, dtype=np.float32),
    )


def pairwise_accuracy(scores: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray, y_ij: np.ndarray) -> float:
    if len(idx_i) == 0:
        return float("nan")
    pred = (scores[idx_i] > scores[idx_j]).astype(np.float32)
    return float(np.mean(pred == y_ij))


def train_leap_model(
    model: LEAPStyleComparator,
    batch: dict[str, torch.Tensor],
    query_uids: list[str],
    latencies_s: np.ndarray,
    *,
    model_cfg: dict[str, Any],
    seed: int = 2026,
    max_epochs_override: int | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    tr_cfg = model_cfg["train"]
    min_gap = float(model_cfg["leap"]["min_rel_gap"])
    ii, jj, yy = build_pairs(query_uids, latencies_s, min_rel_gap=min_gap)
    if len(ii) == 0:
        raise ValueError("No plan pairs exceed min_rel_gap for LEAP training")

    ii_t = torch.from_numpy(ii)
    jj_t = torch.from_numpy(jj)
    yy_t = torch.from_numpy(yy)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["lr"]), weight_decay=float(tr_cfg["weight_decay"]))
    loss_fn = nn.BCEWithLogitsLoss()
    max_epochs = int(max_epochs_override if max_epochs_override is not None else tr_cfg["max_epochs"])

    last_loss = 0.0
    for _ in range(max_epochs):
        model.train()
        opt.zero_grad()
        scores = model(**batch)
        logits = model.preference_logit(scores[ii_t], scores[jj_t])
        loss = loss_fn(logits, yy_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip"]))
        opt.step()
        last_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        s_np = model(**batch).numpy()
    acc = pairwise_accuracy(s_np, ii, jj, yy)
    return {"epochs_run": max_epochs, "final_bce": last_loss, "pairwise_acc": acc, "n_pairs": int(len(ii))}


def adapt_leap_head(
    model: LEAPStyleComparator,
    batch: dict[str, torch.Tensor],
    query_uids: list[str],
    latencies_s: np.ndarray,
    *,
    lr: float = 1e-3,
    steps: int = 100,
    l2sp: float = 1e-2,
    min_rel_gap: float = 0.05,
) -> LEAPStyleComparator:
    """Fine-tune score head g only on target calibration pairs with L2-SP (ARCHITECTURE.md §6)."""
    cloned = copy.deepcopy(model)
    cloned.eval()
    for p in cloned.encoder.parameters():
        p.requires_grad_(False)
    for p in cloned.head.parameters():
        p.requires_grad_(True)

    ii, jj, yy = build_pairs(query_uids, latencies_s, min_rel_gap=min_rel_gap)
    if len(ii) == 0:
        return cloned

    with torch.no_grad():
        emb = cloned.encode(**batch).detach()
    ii_t, jj_t, yy_t = torch.from_numpy(ii), torch.from_numpy(jj), torch.from_numpy(yy)
    source_params = [p.detach().clone() for p in cloned.head.parameters()]
    opt = torch.optim.Adam(cloned.head.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(steps):
        opt.zero_grad()
        scores = cloned.head(emb)
        loss = loss_fn(cloned.preference_logit(scores[ii_t], scores[jj_t]), yy_t)
        reg = sum(torch.sum((p - p0) ** 2) for p, p0 in zip(cloned.head.parameters(), source_params))
        (loss + l2sp * reg).backward()
        opt.step()

    cloned.eval()
    return cloned
