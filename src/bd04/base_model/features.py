"""Feature encoding for Spark physical plans (ARCHITECTURE.md §2.1).

Tensors per plan (batched with collate_plans):
  - node_sem:    [B, N, 64]
  - node_struct: [B, N, N]  (S[i,j]=+1 if j is child of i, -1 if j is parent of i, else 0)
  - node_stats:  [B, N, 10] (scaled log1p(est_rows), log1p(est_bytes), + 8-d data embedding)
  - res:         [B, 12]    (divided by fixed maxima in configs/features.yaml)
  - mask:        [B, N]     (bool)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from bd04.base_model.data_stats import DATA_EMB_DIM
from bd04.base_model.word2vec import embed_node_tokens, tokenize_node_text


def encode_resources(resources: dict[str, float], feat_cfg: dict[str, Any]) -> np.ndarray:
    """Scale the 12 resource features in exact features.yaml:res_order."""
    order: list[str] = feat_cfg["res_order"]
    maxima: list[float] = feat_cfg["res_max"]
    missing = [k for k in order if k not in resources]
    if missing:
        raise KeyError(f"Missing resource key(s) in plan record: {missing}")
    vals = np.array([float(resources[k]) / float(m) for k, m in zip(order, maxima)], dtype=np.float32)
    return vals


def encode_plan(
    plan_record: dict[str, Any],
    w2v,
    table_embeddings: dict[str, np.ndarray],
    feat_cfg: dict[str, Any],
    *,
    w2v_dim: int = 64,
    data_emb_dim: int = DATA_EMB_DIM,
) -> dict[str, np.ndarray | int]:
    """Encode one plan record into fixed-size numpy arrays.

    Raises ValueError if len(nodes) > max_nodes (never truncates).
    """
    max_nodes = int(feat_cfg["max_nodes"])
    max_log_rows = float(feat_cfg["max_log_rows"])
    max_log_bytes = float(feat_cfg["max_log_bytes"])

    nodes = plan_record.get("nodes", [])
    n_nodes = len(nodes)
    if n_nodes == 0:
        raise ValueError(f"Plan {plan_record.get('plan_id')} has 0 nodes")
    if n_nodes > max_nodes:
        raise ValueError(
            f"Plan {plan_record.get('plan_id')} has {n_nodes} nodes, exceeding max_nodes={max_nodes}. "
            "Raise max_nodes in configs/features.yaml; never truncate."
        )

    node_sem = np.zeros((max_nodes, w2v_dim), dtype=np.float32)
    node_struct = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    node_stats = np.zeros((max_nodes, 2 + data_emb_dim), dtype=np.float32)
    mask = np.zeros((max_nodes,), dtype=bool)

    for i, node in enumerate(nodes):
        mask[i] = True
        tokens = tokenize_node_text(str(node.get("text", "")))
        node_sem[i] = embed_node_tokens(tokens, w2v, dim=w2v_dim)

        for ch_idx in node.get("children", []):
            j = int(ch_idx)
            if 0 <= j < n_nodes:
                node_struct[i, j] = 1.0
                node_struct[j, i] = -1.0

        est_rows = float(node.get("est_rows", -1.0))
        est_bytes = float(node.get("est_bytes", -1.0))
        scaled_rows = float(np.log1p(max(est_rows, 0.0))) / max_log_rows if est_rows >= 0 else 0.0
        scaled_bytes = float(np.log1p(max(est_bytes, 0.0))) / max_log_bytes if est_bytes >= 0 else 0.0
        node_stats[i, 0] = scaled_rows
        node_stats[i, 1] = scaled_bytes

        tables = [str(t).lower() for t in node.get("tables", [])]
        t_vecs = [table_embeddings[t] for t in tables if t in table_embeddings]
        if t_vecs:
            node_stats[i, 2 : 2 + data_emb_dim] = np.mean(t_vecs, axis=0)

    res = encode_resources(plan_record["resources"], feat_cfg)
    return {
        "node_sem": node_sem,
        "node_struct": node_struct,
        "node_stats": node_stats,
        "res": res,
        "mask": mask,
        "root_idx": n_nodes - 1,  # post-order: root is last node
    }


def collate_plans(encoded_list: list[dict[str, np.ndarray | int]]) -> dict[str, torch.Tensor]:
    """Stack encoded plan dicts into batched PyTorch tensors."""
    if not encoded_list:
        raise ValueError("Cannot collate empty list of plans")
    return {
        "node_sem": torch.from_numpy(np.stack([e["node_sem"] for e in encoded_list], axis=0)),
        "node_struct": torch.from_numpy(np.stack([e["node_struct"] for e in encoded_list], axis=0)),
        "node_stats": torch.from_numpy(np.stack([e["node_stats"] for e in encoded_list], axis=0)),
        "res": torch.from_numpy(np.stack([e["res"] for e in encoded_list], axis=0)),
        "mask": torch.from_numpy(np.stack([e["mask"] for e in encoded_list], axis=0)),
        "root_idx": torch.tensor([int(e["root_idx"]) for e in encoded_list], dtype=torch.long),
    }
