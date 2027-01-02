"""Hardware-agnostic structural zero-shot cost model baseline (Stage 4 guide addition).

Note: This is a lightweight tree-ensemble zero-shot baseline over plan structure, operator/join
counts, estimated cardinalities/bytes, missingness fractions, and table-summary statistics.
It uses zero target-hardware labels and is NOT claimed to be an exact reproduction of any
unopened external zero-shot GNN paper.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def extract_structural_features(plans: list[dict[str, Any]], feat_cfg: dict[str, Any]) -> np.ndarray:
    """Build compact per-plan numeric feature vector for the structural zero-shot baseline."""
    op_vocab = list(feat_cfg["op_vocab"])
    join_ops = list(feat_cfg["join_ops"])
    rows: list[list[float]] = []

    for plan in plans:
        nodes = plan.get("nodes", [])
        n_nodes = max(len(nodes), 1)
        op_counts = {op: 0.0 for op in op_vocab}
        join_counts = {j: 0.0 for j in join_ops}
        est_rows_vals: list[float] = []
        est_bytes_vals: list[float] = []
        miss_r = 0.0
        miss_b = 0.0
        n_scans = 0.0
        max_children = 0.0

        for n in nodes:
            op = str(n.get("op", ""))
            for k in op_vocab:
                if op.startswith(k) or k in op:
                    op_counts[k] += 1.0
                    break
            for j in join_ops:
                if j in op:
                    join_counts[j] += 1.0
            er = float(n.get("est_rows", -1.0))
            eb = float(n.get("est_bytes", -1.0))
            if er >= 0.0:
                est_rows_vals.append(np.log1p(er))
            else:
                miss_r += 1.0
            if eb >= 0.0:
                est_bytes_vals.append(np.log1p(eb))
            else:
                miss_b += 1.0
            if "Scan" in op:
                n_scans += 1.0
            max_children = max(max_children, float(len(n.get("children", []))))

        # Tree depth from post-order list
        depths: list[int] = [0] * len(nodes)
        for i, n in enumerate(nodes):
            ch = n.get("children", [])
            if ch:
                depths[i] = 1 + max(depths[c] for c in ch if 0 <= c < i)
        tree_depth = float(max(depths)) if depths else 0.0

        r_max = float(max(est_rows_vals)) if est_rows_vals else 0.0
        r_sum = float(sum(est_rows_vals)) if est_rows_vals else 0.0
        r_mean = float(np.mean(est_rows_vals)) if est_rows_vals else 0.0
        b_max = float(max(est_bytes_vals)) if est_bytes_vals else 0.0
        b_sum = float(sum(est_bytes_vals)) if est_bytes_vals else 0.0
        b_mean = float(np.mean(est_bytes_vals)) if est_bytes_vals else 0.0

        vec = [
            float(len(nodes)),
            tree_depth,
            n_scans,
            max_children,
            r_max, r_sum, r_mean,
            b_max, b_sum, b_mean,
            miss_r / n_nodes,
            miss_b / n_nodes,
        ]
        vec.extend(op_counts[k] for k in op_vocab)
        vec.extend(join_counts[j] for j in join_ops)
        rows.append(vec)

    return np.asarray(rows, dtype=np.float32)


class ZeroShotQuantileBaseline:
    """Quantile HistGradientBoostingRegressor over plan-structure features (no target training)."""

    def __init__(self, quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95), seed: int = 2026) -> None:
        self.quantiles = quantiles
        self.seed = seed
        self.models: dict[float, HistGradientBoostingRegressor] = {}

    def fit(self, X: np.ndarray, y_actual_s: np.ndarray) -> "ZeroShotQuantileBaseline":
        y_log = np.log(np.maximum(np.asarray(y_actual_s, dtype=np.float64), 0.001))
        for i, q in enumerate(self.quantiles):
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=120,
                max_depth=5,
                min_samples_leaf=5,
                l2_regularization=1.0,
                random_state=self.seed + i,
            )
            m.fit(X, y_log)
            self.models[q] = m
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q05 = self.models[self.quantiles[0]].predict(X)
        q50 = self.models[self.quantiles[1]].predict(X)
        q95 = self.models[self.quantiles[2]].predict(X)
        # Enforce non-crossing
        q05 = np.minimum(q05, q50)
        q95 = np.maximum(q95, q50)
        return q05, q50, q95
