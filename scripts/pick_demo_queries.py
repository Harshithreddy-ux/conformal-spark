"""Pick 3 honest demo test queries (gain, unchanged, regression/missed) -> demo/queries.yaml."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select 3 demo queries from exp4 results")
    parser.add_argument("--exp4", type=Path, default=Path("results/csv/exp4_end_to_end_latency.csv"))
    parser.add_argument("--out", type=Path, default=Path("demo/queries.yaml"))
    args = parser.parse_args(argv)

    if not args.exp4.exists():
        print(f"ERROR: {args.exp4} not found. Run Exp4 first.")
        return 1

    df = pd.read_csv(args.exp4)
    filt = df[(df["method"] == "few_shot_affine") & (df["rule"] == "upper") & (df["K"] == 10)]
    filt = filt[(filt["default_median_s"] >= 5.0) & (filt["default_median_s"] <= 60.0)]
    if filt.empty:
        print("ERROR: No test queries with default latency in [5, 60] s.")
        return 1

    agg = filt.groupby("query_uid", as_index=False).agg(
        total_s=("total_s", "median"),
        default_s=("default_median_s", "median"),
    )
    agg["gain_ratio"] = agg["default_s"] / agg["total_s"].clip(lower=0.001)

    best_gain = str(agg.sort_values("gain_ratio", ascending=False).iloc[0]["query_uid"])
    unchanged = str(agg.iloc[(agg["gain_ratio"] - 1.0).abs().argsort().iloc[0]]["query_uid"])
    worst = str(agg.sort_values("gain_ratio", ascending=True).iloc[0]["query_uid"])

    payload = {"gain": best_gain, "unchanged": unchanged, "regression_or_missed": worst}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(f"Wrote {args.out}: {payload}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
