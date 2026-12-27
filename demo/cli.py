"""BD-04 interactive CLI demo (LIVE_DEMO_SPEC.md).

Supports:
  - --replay (default): displays stored predictions and measured latencies with "REPLAY: recorded <ts>" banner.
  - --live: runs against the target T1 Docker Spark cluster with "LIVE" banner.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

COLUMNS = ["plan_id", "hint sets", "joins (BHJ/SMJ/SHJ)", "lower_s", "median_s", "upper_s", "chosen", "default", "actual_s"]


def count_join_types(nodes: list[dict[str, Any]]) -> str:
    bhj = sum(1 for n in nodes if "BroadcastHashJoin" in str(n.get("op", "")))
    smj = sum(1 for n in nodes if "SortMergeJoin" in str(n.get("op", "")))
    shj = sum(1 for n in nodes if "ShuffledHashJoin" in str(n.get("op", "")))
    return f"{bhj}/{smj}/{shj}"


def format_demo_table(
    rows: list[dict[str, Any]],
    *,
    mode: str = "replay",
    timestamp: str = "unknown",
    overhead_ms: float = 0.0,
) -> str:
    """Format candidate table and footer per LIVE_DEMO_SPEC.md."""
    banner = f"REPLAY: recorded {timestamp}" if mode == "replay" else "LIVE"
    lines = [f"=== {banner} ==="]
    header = " | ".join(COLUMNS)
    lines.append(header)
    lines.append("-" * len(header))

    chosen_actual = None
    default_actual = None
    for r in rows:
        chosen_mark = "*" if r.get("chosen") else ""
        default_mark = "*" if r.get("default") else ""
        actual = r.get("actual_s")
        actual_str = f"{actual:.3f}" if actual is not None else "n/a"
        if r.get("chosen") and actual is not None:
            chosen_actual = float(actual)
        if r.get("default") and actual is not None:
            default_actual = float(actual)
        lines.append(
            " | ".join(
                [
                    str(r["plan_id"]),
                    ",".join(r.get("hintset_aliases", [])),
                    str(r.get("joins", "0/0/0")),
                    f"{float(r['lower_s']):.3f}",
                    f"{float(r['median_s']):.3f}",
                    f"{float(r['upper_s']):.3f}",
                    chosen_mark,
                    default_mark,
                    actual_str,
                ]
            )
        )

    if chosen_actual and default_actual and chosen_actual > 0:
        speedup = default_actual / chosen_actual
        lines.append(f"Speed-up (default/chosen): {speedup:.2f}x | Selection overhead: {overhead_ms:.1f} ms")
    else:
        lines.append(f"Speed-up: n/a | Selection overhead: {overhead_ms:.1f} ms")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BD-04 Demo CLI")
    parser.add_argument("--query", required=True, help="query_uid (e.g. tpch-sf1-q3-v0)")
    parser.add_argument("--k", type=int, choices=[0, 5, 10, 20], default=10)
    parser.add_argument("--rule", choices=["upper", "median"], default="upper")
    parser.add_argument("--fold", default="auto")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--replay", action="store_true", default=True)
    mode_group.add_argument("--live", action="store_true")
    parser.add_argument("--exp4", type=Path, default=Path("results/csv/exp4_end_to_end_latency.csv"))
    args = parser.parse_args(argv)

    if args.live:
        print("=== LIVE ===")
        print("ERROR: Live demo requires a running target T1 Docker Spark cluster and trained models.")
        print("Offer replay mode (--replay) once exp4_end_to_end_latency.csv is generated.")
        return 1

    if not args.exp4.exists():
        print(f"ERROR: Replay file not found: {args.exp4}. Run Exp4 on real Spark data first.")
        return 1

    import pandas as pd

    df = pd.read_csv(args.exp4)
    sub = df[(df["query_uid"] == args.query) & (df["rule"] == args.rule)]
    if sub.empty:
        print(f"No recorded replay rows found for query={args.query}, rule={args.rule}")
        return 1
    ts = str(sub["timestamp_utc"].iloc[0])
    print(f"=== REPLAY: recorded {ts} ===")
    print(sub.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
