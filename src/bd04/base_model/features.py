"""Feature encoding for Spark physical plans (ARCHITECTURE.md §2.1 + explicit op/join audit fix).

Tensors per plan (batched with collate_plans):
  - node_sem:    [B, N, 64]      (word2vec mean per node; <unk> = zeros)
  - node_op:     [B, N, K_op]    (explicit one-hot operator & join-type vector)
  - node_struct: [B, N, N]       (S[i,j]=+1 if j is child of i, -1 if j is parent of i, else 0)
  - node_stats:  [B, N, 12]      (scaled log1p(est_rows), log1p(est_bytes), rows_missing, bytes_missing, + 8-d data emb)
  - plan_joins:  [B, K_join]     (plan-level normalized join-type counts so pooling never erases join strategy)
  - res:         [B, 12]         (divided by fixed maxima in configs/features.yaml)
  - mask:        [B, N]          (bool)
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
    return np.array([float(resources[k]) / float(m) for k, m in zip(order, maxima)], dtype=np.float32)


def _match_op_vocab(op_name: str, op_vocab: list[str]) -> int:
    """Map a Spark nodeName() to its explicit operator vocabulary index ('Other' fallback)."""
    raw = op_name.strip()
    if raw in op_vocab:
        return op_vocab.index(raw)
    # Match prefixes (e.g. 'FileScan parquet' -> 'FileScan', 'SortMergeJoinExec' -> 'SortMergeJoin')
    for idx, tok in enumerate(op_vocab):
        if tok != "Other" and raw.startswith(tok):
            return idx
    for idx, tok in enumerate(op_vocab):
        if tok != "Other" and tok.lower() in raw.lower():
            return idx
    return op_vocab.index("Other") if "Other" in op_vocab else len(op_vocab) - 1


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
    op_vocab: list[str] = feat_cfg["op_vocab"]
    join_ops: list[str] = feat_cfg["join_ops"]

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
    node_op = np.zeros((max_nodes, len(op_vocab)), dtype=np.float32)
    node_struct = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    # [scaled_rows, scaled_bytes, rows_missing, bytes_missing, 8-d data_emb]
    node_stats = np.zeros((max_nodes, 4 + data_emb_dim), dtype=np.float32)
    plan_joins = np.zeros((len(join_ops),), dtype=np.float32)
    mask = np.zeros((max_nodes,), dtype=bool)

    for i, node in enumerate(nodes):
        mask[i] = True
        op_name = str(node.get("op", ""))
        tokens = tokenize_node_text(str(node.get("text", "")))
        node_sem[i] = embed_node_tokens(tokens, w2v, dim=w2v_dim)

        # Explicit one-hot operator & join type encoding
        op_idx = _match_op_vocab(op_name, op_vocab)
        node_op[i, op_idx] = 1.0
        for j_pos, j_op in enumerate(join_ops):
            if j_op in op_name or op_name.startswith(j_op):
                plan_joins[j_pos] += 1.0

        for ch_idx in node.get("children", []):
            j = int(ch_idx)
            if 0 <= j < n_nodes:
                node_struct[i, j] = 1.0
                node_struct[j, i] = -1.0

        est_rows = float(node.get("est_rows", -1.0))
        est_bytes = float(node.get("est_bytes", -1.0))
        rows_missing = 1.0 if est_rows < 0 else 0.0
        bytes_missing = 1.0 if est_bytes < 0 else 0.0
        scaled_rows = float(np.log1p(max(est_rows, 0.0))) / max_log_rows if est_rows >= 0 else 0.0
        scaled_bytes = float(np.log1p(max(est_bytes, 0.0))) / max_log_bytes if est_bytes >= 0 else 0.0
        node_stats[i, 0] = scaled_rows
        node_stats[i, 1] = scaled_bytes
        node_stats[i, 2] = rows_missing
        node_stats[i, 3] = bytes_missing

        tables = [str(t).lower() for t in node.get("tables", [])]
        t_vecs = [table_embeddings[t] for t in tables if t in table_embeddings]
        if t_vecs:
            node_stats[i, 4 : 4 + data_emb_dim] = np.mean(t_vecs, axis=0)

    # Scale join counts cleanly (typical queries have 0..10 joins)
    plan_joins = plan_joins / 10.0
    res = encode_resources(plan_record["resources"], feat_cfg)
    return {
        "node_sem": node_sem,
        "node_op": node_op,
        "node_struct": node_struct,
        "node_stats": node_stats,
        "plan_joins": plan_joins,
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
        "node_op": torch.from_numpy(np.stack([e["node_op"] for e in encoded_list], axis=0)),
        "node_struct": torch.from_numpy(np.stack([e["node_struct"] for e in encoded_list], axis=0)),
        "node_stats": torch.from_numpy(np.stack([e["node_stats"] for e in encoded_list], axis=0)),
        "plan_joins": torch.from_numpy(np.stack([e["plan_joins"] for e in encoded_list], axis=0)),
        "res": torch.from_numpy(np.stack([e["res"] for e in encoded_list], axis=0)),
        "mask": torch.from_numpy(np.stack([e["mask"] for e in encoded_list], axis=0)),
        "root_idx": torch.tensor([int(e["root_idx"]) for e in encoded_list], dtype=torch.long),
    }
