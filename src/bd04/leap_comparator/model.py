"""LEAP-style pairwise plan comparator (ARCHITECTURE.md §6).

Only the pairwise comparison idea is reproduced (no progressive enumeration).
Encoder matches ARCHITECTURE.md §2.2 (own weights).
Score g(emb) = MLP 64-64-1; lower is faster.
Preference logit: g(i) - g(j), antisymmetric by construction.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from bd04.base_model.model import RAALEncoder


class PairwiseScoreHead(nn.Module):
    """MLP 64 -> 64 -> 1 returning scalar score g(emb); lower is faster."""

    def __init__(self, emb_dim: int = 64, hidden: tuple[int, int] = (64, 64)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb).squeeze(-1)


class LEAPStyleComparator(nn.Module):
    """Own RAALEncoder + PairwiseScoreHead."""

    def __init__(self, encoder: RAALEncoder, head: PairwiseScoreHead | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head or PairwiseScoreHead(emb_dim=encoder.emb_dim)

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

    def score(
        self,
        node_sem: torch.Tensor,
        node_struct: torch.Tensor,
        node_stats: torch.Tensor,
        res: torch.Tensor,
        mask: torch.Tensor,
        root_idx: torch.Tensor,
    ) -> torch.Tensor:
        return self.head(self.encode(node_sem, node_struct, node_stats, res, mask, root_idx))

    def preference_logit(self, score_i: torch.Tensor, score_j: torch.Tensor) -> torch.Tensor:
        """Antisymmetric logit g(i) - g(j); positive predicts t_i > t_j."""
        return score_i - score_j

    def forward(
        self,
        node_sem: torch.Tensor,
        node_struct: torch.Tensor,
        node_stats: torch.Tensor,
        res: torch.Tensor,
        mask: torch.Tensor,
        root_idx: torch.Tensor,
    ) -> torch.Tensor:
        return self.score(node_sem, node_struct, node_stats, res, mask, root_idx)
