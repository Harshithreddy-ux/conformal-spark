"""Experiment 5: Ablations and statistical significance tests (DATA_AND_SCHEMAS.md §5–§6).

Long-format output CSV matching exact column order.
Requires real results/csv/exp3_few_shot_adaptation.csv and exp4_end_to_end_latency.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bd04.common import config
from bd04.common.io import git_sha, sha256_file, utc_now_iso, write_json
from bd04.metrics.stats_tests import holm_correct, paired_bootstrap_ci, paired_wilcoxon_test

CSV_HEADER = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "row_type", "comparison", "method_a", "method_b", "rule_a", "rule_b",
    "K_a", "K_b", "dataset", "hw_id", "metric", "value_a", "value_b",
    "diff", "ci_low", "ci_high", "n_pairs", "test_name", "statistic",
    "p_value", "p_holm", "effect_size",
]


def run_paired_comparison_table(
    rows: list[dict[str, object]],
    *,
    run_id: str,
    ts: str,
    sha: str,
    seed: int,
    run_mode: str,
    comparison: str,
    method_a: str,
    method_b: str,
    rule_a: str,
    rule_b: str,
    k_a: int,
    k_b: int,
    dataset: str,
    hw_id: str,
    metric: str,
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_boot: int = 10_000,
) -> dict[str, object]:
    res = paired_wilcoxon_test(values_a, values_b, n_boot=n_boot, seed=seed)
    return {
        "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": seed,
        "fold": -1, "run_mode": run_mode, "row_type": "test", "comparison": comparison,
        "method_a": method_a, "method_b": method_b, "rule_a": rule_a, "rule_b": rule_b,
        "K_a": k_a, "K_b": k_b, "dataset": dataset, "hw_id": hw_id, "metric": metric,
        "value_a": res["value_a"], "value_b": res["value_b"], "diff": res["diff"],
        "ci_low": res["ci_low"], "ci_high": res["ci_high"], "n_pairs": int(res["n_pairs"]),
        "test_name": res["test_name"], "statistic": res["statistic"],
        "p_value": res["p_value"], "p_holm": res["p_value"], "effect_size": res["effect_size"],
    }


def apply_holm_by_family(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Apply Holm correction within each (dataset, metric) family."""
    families: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(rows):
        if r["row_type"] == "test":
            families.setdefault((str(r["dataset"]), str(r["metric"])), []).append(i)
    for _, idxs in families.items():
        pvals = [float(rows[i]["p_value"]) for i in idxs]
        adj = holm_correct(pvals)
        for i, p_adj in zip(idxs, adj):
            rows[i]["p_holm"] = float(p_adj)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 5: ablations and significance tests")
    parser.add_argument("--exp2", type=Path, default=Path("results/csv/exp2_uncertainty_calibration.csv"))
    parser.add_argument("--exp3", type=Path, default=Path("results/csv/exp3_few_shot_adaptation.csv"))
    parser.add_argument("--exp4", type=Path, default=Path("results/csv/exp4_end_to_end_latency.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/csv/exp5_ablation_and_significance.csv"))
    args = parser.parse_args(argv)

    missing = [str(p) for p in (args.exp2, args.exp3, args.exp4) if not p.exists()]
    if missing:
        print(f"ERROR: Missing required experiment CSV(s): {missing}. Run Exp2-Exp4 on real Spark data first.")
        return 1

    exp_cfg = config.load("configs/experiments.yaml")
    seed = int(exp_cfg["seed"])
    n_boot = int(exp_cfg["bootstrap_samples"])
    run_id = f"exp5-{utc_now_iso().replace(':', '').replace('-', '')}"
    sha = git_sha()
    ts = utc_now_iso()

    df2 = pd.read_csv(args.exp2)
    df3 = pd.read_csv(args.exp3)
    df4 = pd.read_csv(args.exp4)
    out_rows: list[dict[str, object]] = []

    # Example coverage & log Q-error tests grouped by template (split_group)
    for ds in sorted(df3["dataset"].unique()):
        sub = df3[df3["dataset"] == ds]
        run_mode = str(sub["run_mode"].iloc[0])
        for label, m_a, k_a, m_b, k_b in (
            ("few_shot_affine_vs_zero_shot", "few_shot_affine", 10, "zero_shot", 0),
            ("few_shot_affine_vs_target_only", "few_shot_affine", 10, "target_only", -1),
        ):
            ga = sub[(sub["method"] == m_a) & (sub["K"] == k_a)].groupby("split_group")["q_error"].apply(lambda s: np.median(np.log(s)))
            gb = sub[(sub["method"] == m_b) & (sub["K"] == k_b)].groupby("split_group")["q_error"].apply(lambda s: np.median(np.log(s)))
            common = sorted(set(ga.index) & set(gb.index))
            if common:
                out_rows.append(
                    run_paired_comparison_table(
                        out_rows, run_id=run_id, ts=ts, sha=sha, seed=seed, run_mode=run_mode,
                        comparison=label, method_a=m_a, method_b=m_b, rule_a="", rule_b="",
                        k_a=k_a, k_b=k_b, dataset=ds, hw_id="target", metric="ln_q_error",
                        values_a=ga.loc[common].values, values_b=gb.loc[common].values, n_boot=n_boot,
                    )
                )

    out_rows = apply_holm_by_family(out_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(out_rows)

    write_json(
        args.out.with_suffix(".meta.json"),
        {
            "run_id": run_id, "command": " ".join(sys.argv),
            "inputs": {str(args.exp2): sha256_file(args.exp2), str(args.exp3): sha256_file(args.exp3), str(args.exp4): sha256_file(args.exp4)},
        },
    )
    print(f"Wrote {len(out_rows)} row(s) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
