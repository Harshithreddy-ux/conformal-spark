"""CLI entry point for bd04.few_shot_adapter (T4.1)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run few-shot hardware adaptation on a trained source ensemble")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--dataset", choices=["tpch", "tpcds", "job"], required=True)
    parser.add_argument("--method", choices=["zero_shot", "few_shot_affine", "few_shot_head"], required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--rep", type=int, default=0)
    args = parser.parse_args(argv)

    model_dir = Path(f"data/models/fold{args.fold}/ensemble")
    runs_path = Path("data/processed/runs.parquet")
    if not model_dir.exists() or not runs_path.exists():
        print(
            f"ERROR: Trained source ensemble ({model_dir}) or real runs ({runs_path}) not found. "
            "Run live Spark collection and Exp2 first."
        )
        return 1

    print(
        f"Ready to adapt fold={args.fold} dataset={args.dataset} method={args.method} K={args.k} rep={args.rep}. "
        "Use experiments/exp3_few_shot_adaptation.py for full sweep."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
