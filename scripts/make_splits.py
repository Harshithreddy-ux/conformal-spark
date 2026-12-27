"""Build 5-fold template-grouped splits and nested K-shot calibration pools.

Follows DATA_AND_SCHEMAS.md §3 exactly:
- Unit = split_group ({dataset}:{template_id}).
- 5 folds per dataset, seeded shuffle of templates.
- For fold f:
    test       = fold f
    calib_pool = fold (f + 1) % 5
    val        = 15% of remaining 3 folds' templates (min 2)
    train      = rest of remaining 3 folds' templates
- 5 repeats (rep 0..4) per fold & dataset:
    seeded round-robin ordering over calib_pool templates so K=5 ⊂ K=10 ⊂ K=20.
- Fails loudly if any calib_pool has fewer than 20 queries.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

from bd04.common import config
from bd04.common.ids import make_query_uid, make_split_group, parse_template_id
from bd04.common.seed import derive_seed

SPLIT_HEADER = ["fold", "dataset", "split_group", "query_uid", "role", "calib_rep", "calib_rank"]


def discover_queries(workloads_cfg: dict) -> dict[str, list[dict[str, object]]]:
    """Discover all query_uids present under data/queries/{dataset}/*-v*.sql across SFs."""
    discovered: dict[str, list[dict[str, object]]] = {}
    for ds_name, ds_cfg in workloads_cfg["datasets"].items():
        qdir = Path(ds_cfg["query_dir"])
        if not qdir.exists():
            raise FileNotFoundError(f"Query directory missing: {qdir}. Run scripts/fetch_queries.sh first.")
        entries: list[dict[str, object]] = []
        for sql_path in sorted(qdir.glob("*-v*.sql")):
            stem = sql_path.stem  # e.g. q3-v0
            query_id, v_part = stem.rsplit("-v", 1)
            variant = int(v_part)
            template_id = parse_template_id(ds_name, query_id)
            split_group = make_split_group(ds_name, template_id)
            for sf in ds_cfg["sfs"]:
                query_uid = make_query_uid(ds_name, sf, query_id, variant)
                entries.append(
                    {
                        "dataset": ds_name,
                        "sf": sf,
                        "query_id": query_id,
                        "variant": variant,
                        "template_id": template_id,
                        "split_group": split_group,
                        "query_uid": query_uid,
                    }
                )
        if not entries:
            raise ValueError(f"No SQL query files found in {qdir}")
        discovered[ds_name] = entries
    return discovered


def _round_robin_order(
    by_template: dict[str, list[str]],
    rng: random.Random,
    max_k: int,
) -> list[str]:
    """Produce a seeded round-robin ordering over templates."""
    templates = list(by_template.keys())
    rng.shuffle(templates)
    shuffled_buckets: dict[str, list[str]] = {}
    for t in templates:
        bucket = list(by_template[t])
        rng.shuffle(bucket)
        shuffled_buckets[t] = bucket

    ordered: list[str] = []
    idx = 0
    while len(ordered) < max_k:
        progressed = False
        for t in templates:
            b = shuffled_buckets[t]
            if idx < len(b):
                ordered.append(b[idx])
                progressed = True
                if len(ordered) >= max_k:
                    break
        if not progressed:
            break
        idx += 1
    return ordered


def build_splits(
    queries_by_dataset: dict[str, list[dict[str, object]]],
    seed: int = 2026,
    n_folds: int = 5,
    val_fraction: float = 0.15,
    reps: int = 5,
    max_k: int = 20,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for ds_name in sorted(queries_by_dataset.keys()):
        entries = queries_by_dataset[ds_name]
        by_group: dict[str, list[str]] = defaultdict(list)
        for e in entries:
            by_group[str(e["split_group"])].append(str(e["query_uid"]))
        groups = sorted(by_group.keys())
        if len(groups) < n_folds:
            raise ValueError(f"{ds_name}: only {len(groups)} templates for {n_folds} folds")

        rng = random.Random(derive_seed(seed, ds_name, "folds"))
        rng.shuffle(groups)

        # Round-robin assign templates to folds so fold sizes are balanced
        fold_groups: list[list[str]] = [[] for _ in range(n_folds)]
        for i, g in enumerate(groups):
            fold_groups[i % n_folds].append(g)

        for f in range(n_folds):
            test_groups = set(fold_groups[f])
            calib_groups = set(fold_groups[(f + 1) % n_folds])
            remaining = [g for fi in range(n_folds) if fi not in (f, (f + 1) % n_folds) for g in fold_groups[fi]]
            val_rng = random.Random(derive_seed(seed, ds_name, f, "val"))
            rem_shuffled = list(remaining)
            val_rng.shuffle(rem_shuffled)
            n_val = max(2, math.ceil(len(rem_shuffled) * val_fraction))
            val_groups = set(rem_shuffled[:n_val])
            train_groups = set(rem_shuffled[n_val:])

            # Emit train, val, test rows
            for role, gset in (("train", train_groups), ("val", val_groups), ("test", test_groups)):
                for g in sorted(gset):
                    for q_uid in sorted(by_group[g]):
                        rows.append(
                            {
                                "fold": f,
                                "dataset": ds_name,
                                "split_group": g,
                                "query_uid": q_uid,
                                "role": role,
                                "calib_rep": "",
                                "calib_rank": "",
                            }
                        )

            # Check calib_pool size strictly
            calib_by_template = {g: sorted(by_group[g]) for g in sorted(calib_groups)}
            total_calib = sum(len(v) for v in calib_by_template.values())
            if total_calib < max_k:
                raise RuntimeError(
                    f"{ds_name} fold {f}: calib_pool has {total_calib} queries (< {max_k}). "
                    "Add variants or check query files."
                )

            for rep in range(reps):
                rep_rng = random.Random(derive_seed(seed, ds_name, f, "calib", rep))
                ordered = _round_robin_order(calib_by_template, rep_rng, max_k=max_k)
                rank_map = {q_uid: rank for rank, q_uid in enumerate(ordered, start=1)}
                for g in sorted(calib_groups):
                    for q_uid in sorted(by_group[g]):
                        rows.append(
                            {
                                "fold": f,
                                "dataset": ds_name,
                                "split_group": g,
                                "query_uid": q_uid,
                                "role": "calib_pool",
                                "calib_rep": rep,
                                "calib_rank": rank_map.get(q_uid, ""),
                            }
                        )
    return rows


def write_splits_csv(rows: list[dict[str, object]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create 5-fold template-grouped splits.csv")
    parser.add_argument("--workloads", default="configs/workloads.yaml")
    parser.add_argument("--experiments", default="configs/experiments.yaml")
    parser.add_argument("--out", type=Path, default=Path("data/processed/splits.csv"))
    args = parser.parse_args(argv)

    wl = config.load(args.workloads)
    ex = config.load(args.experiments)
    queries = discover_queries(wl)
    max_k = max(ex["ks"])
    rows = build_splits(
        queries,
        seed=ex["seed"],
        n_folds=ex["folds"],
        val_fraction=ex["val_template_fraction"],
        reps=ex["reps"],
        max_k=max_k,
    )
    write_splits_csv(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
