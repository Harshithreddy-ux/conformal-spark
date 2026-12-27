"""Statistical significance testing protocol (DATA_AND_SCHEMAS.md §6).

- Pairing unit = template (split_group).
- Wilcoxon signed-rank (two-sided, zero_method='wilcox').
- Effect size = matched-pairs rank-biserial correlation.
- 95% CI of median difference by 10,000 paired bootstraps over templates.
- Holm-Bonferroni correction via statsmodels.stats.multitest.multipletests.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, wilcoxon
from statsmodels.stats.multitest import multipletests


def rank_biserial(diffs: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation: (W+ - W-) / (W+ + W-)."""
    nz = diffs[diffs != 0]
    if len(nz) == 0:
        return 0.0
    ranks = rankdata(np.abs(nz))
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    denom = w_pos + w_neg
    return float((w_pos - w_neg) / denom) if denom > 0 else 0.0


def paired_bootstrap_ci(
    diffs: np.ndarray,
    stat_fn=np.median,
    n_boot: int = 10_000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Paired bootstrap CI over templates."""
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    stats = stat_fn(arr[idx], axis=1)
    lo = float(np.percentile(stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(stats, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def paired_wilcoxon_test(
    values_a: np.ndarray | list[float],
    values_b: np.ndarray | list[float],
    *,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, float]:
    """Run two-sided Wilcoxon signed-rank test + rank-biserial effect size + bootstrap CI."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("values_a and values_b must be non-empty and equal length")
    diffs = a - b
    if np.all(diffs == 0):
        stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        stat, p_val = float(res.statistic), float(res.pvalue)
    ci_lo, ci_hi = paired_bootstrap_ci(diffs, stat_fn=np.median, n_boot=n_boot, seed=seed)
    return {
        "value_a": float(np.median(a)),
        "value_b": float(np.median(b)),
        "diff": float(np.median(diffs)),
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "n_pairs": float(len(a)),
        "test_name": "wilcoxon_signed_rank",
        "statistic": stat,
        "p_value": p_val,
        "effect_size": rank_biserial(diffs),
    }


def holm_correct(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni correction; guarantees p_holm >= p_value."""
    pv = np.asarray(p_values, dtype=np.float64)
    if len(pv) == 0:
        return pv
    _, p_adj, _, _ = multipletests(pv, method="holm")
    return np.maximum(p_adj, pv)
