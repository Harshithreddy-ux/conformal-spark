"""RAAL-style base cost model encoder and point prediction head (ARCHITECTURE.md §2.2).

Architecture:
  x = concat(node_sem, node_struct, node_stats)     # [B, N, 64 + 256 + 10 = 330]
  h = LSTM(input=330, hidden=64, layers=1)(x)       # [B, N, 64]
  a_ij = softmax_{j in children(i)}(q(h_i)·k(h_j)/sqrt(32))
  p_i = sum_j a_ij h_j   (zeros for leaves)
  P = masked_mean_i(p_i)                            # [B, 64]
  b_i = softmax_i(r(res)·s(h_i)/sqrt(32))
  M = sum_i b_i h_i                                 # [B, 64]
  z = concat(P, M, res, root node_stats)            # [B, 150]
  emb = Dropout(0.1)(ReLU(Linear(150,128)(z)))
  emb = ReLU(Linear(128,64)(emb))                   # [B, 64]
  y = Linear(64,1)(emb)                             # ln(latency_s)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RAALEncoder(nn.Module):
    """Tree-sequence LSTM + node-aware & resource-aware attention encoder."""

    def __init__(
        self,
        *,
        sem_dim: int = 64,
        max_nodes: int = 256,
        node_stats_dim: int = 10,
        res_dim: int = 12,
        lstm_hidden: int = 64,
        attn_dim: int = 32,
        dense: tuple[int, int] = (128, 64),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn_dim = attn_dim
        self.scale = math.sqrt(attn_dim)
        input_dim = sem_dim + max_nodes + node_stats_dim

        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=lstm_hidden, num_layers=1, batch_first=True)

        # Node-aware attention (over direct children only)
        self.q_proj = nn.Linear(lstm_hidden, attn_dim)
        self.k_proj = nn.Linear(lstm_hidden, attn_dim)

        # Resource-aware attention (over all valid nodes)
        self.r_proj = nn.Linear(res_dim, attn_dim)
        self.s_proj = nn.Linear(lstm_hidden, attn_dim)

        z_dim = lstm_hidden + lstm_hidden + res_dim + node_stats_dim
        self.fc1 = nn.Linear(z_dim, dense[0])
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dense[0], dense[1])
        self.emb_dim = dense[1]

    def forward(
        self,
        node_sem: torch.Tensor,
        node_struct: torch.Tensor,
        node_stats: torch.Tensor,
        res: torch.Tensor,
        mask: torch.Tensor,
        root_idx: torch.Tensor,
    ) -> torch.Tensor:
        bsz = node_sem.size(0)
        x = torch.cat([node_sem, node_struct, node_stats], dim=-1)
        h, _ = self.lstm(x)  # [B, N, H]

        # 1. Node-aware attention over direct children (node_struct[i,j] == 1)
        q = self.q_proj(h)  # [B, N, A]
        k = self.k_proj(h)  # [B, N, A]
        scores = torch.bmm(q, k.transpose(1, 2)) / self.scale  # [B, N, N]
        child_mask = (node_struct > 0.5) & mask.unsqueeze(1) & mask.unsqueeze(2)
        has_children = child_mask.any(dim=-1)  # [B, N]

        # Avoid NaN for leaf nodes by temporarily masking with -inf only for nodes with children
        masked_scores = scores.masked_fill(~child_mask, -1e9)
        attn_weights = F.softmax(masked_scores, dim=-1)
        attn_weights = attn_weights * has_children.unsqueeze(-1).to(attn_weights.dtype)
        p = torch.bmm(attn_weights, h)  # [B, N, H]; zeros for leaves

        mask_f = mask.unsqueeze(-1).to(p.dtype)
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        P = (p * mask_f).sum(dim=1) / denom  # [B, H]

        # 2. Resource-aware attention over valid nodes
        r_vec = self.r_proj(res).unsqueeze(1)  # [B, 1, A]
        s_vec = self.s_proj(h)  # [B, N, A]
        res_scores = (r_vec * s_vec).sum(dim=-1) / self.scale  # [B, N]
        res_scores = res_scores.masked_fill(~mask, -1e9)
        b_weights = F.softmax(res_scores, dim=-1).unsqueeze(-1)  # [B, N, 1]
        M = (b_weights * h).sum(dim=1)  # [B, H]

        # 3. Root node stats
        batch_arange = torch.arange(bsz, device=node_stats.device)
        root_stats = node_stats[batch_arange, root_idx]  # [B, 10]

        z = torch.cat([P, M, res, root_stats], dim=-1)  # [B, 150]
        emb = self.drop(F.relu(self.fc1(z)))
        emb = F.relu(self.fc2(emb))  # [B, 64]
        return emb


class PointHead(nn.Module):
    """Point prediction head returning ln(latency_s)."""

    def __init__(self, emb_dim: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(emb_dim, 1)

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.proj(emb).squeeze(-1)


class BaseCostModel(nn.Module):
    """Li et al. (2024) / RAAL-style base cost model: separate encoder + point head."""

    def __init__(self, encoder: RAALEncoder, head: PointHead | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head or PointHead(emb_dim=encoder.emb_dim)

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
    ) -> torch.Tensor:
        emb = self.encode(node_sem, node_struct, node_stats, res, mask, root_idx)
        return self.head(emb)
