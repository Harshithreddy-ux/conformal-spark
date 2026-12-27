"""Experiment 1: Base model reproduction (Li et al. 2024 / RAAL) — DATA_AND_SCHEMAS.md §5.

Requires real collected data/processed/{plans.jsonl,runs.parquet,splits.csv}.
Does NOT synthesize or mock experimental rows.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from bd04.base_model.data_stats import extract_table_raw_features, load_data_ae, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.model import BaseCostModel
from bd04.base_model.train import build_base_model, save_artifacts, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import git_sha, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.metrics.qerror import abs_rel_error, q_error, summarize_predictions

CSV_HEADER = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "dataset", "sf", "split_group", "query_uid", "plan_id",
    "hw_id", "alloc_id", "actual_s", "pred_s", "q_error", "abs_rel_error", "status",
]


def _load_labels(runs_path: Path) -> pd.DataFrame:
    runs = pd.read_parquet(runs_path)
    grp = runs.groupby(["query_uid", "plan_id", "hw_id", "alloc_id"], as_index=False).agg(
        actual_s=("latency_s", "median"),
        status=("status", lambda s: "timeout" if (s == "timeout").any() else ("failed" if (s == "failed").any() else "ok")),
        run_mode=("run_mode", "first"),
    )
    return grp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 1: base model reproduction")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--plans", type=Path, default=Path("data/processed/plans.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("data/processed/runs.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--parquet-root", type=Path, default=Path("data/parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/csv/exp1_base_reproduction.csv"))
    args = parser.parse_args(argv)

    for p in (args.plans, args.runs, args.splits):
        if not p.exists():
            print(f"ERROR: Required experimental input missing: {p}. Run real Spark collection first.")
            return 1

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    seed = int(exp_cfg["seed"])
    run_id = f"exp1-{utc_now_iso().replace(':', '').replace('-', '')}"
    sha = git_sha()
    ts = utc_now_iso()

    plans = read_jsonl(args.plans)
    labels_df = _load_labels(args.runs)
    splits_df = pd.read_csv(args.splits)

    # Index plans by (query_uid, plan_id, hw_id, alloc_id)
    plan_index = {
        (p["query_uid"], p["plan_id"], p["hw_id"], p["alloc_id"]): p
        for p in plans
    }

    # Precompute table stats (unsupervised, table statistics only)
    tbl_raw: dict[str, np.ndarray] = {}
    for ds_dir in sorted(args.parquet_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        for sf_dir in sorted(ds_dir.iterdir()):
            if sf_dir.is_dir() and sf_dir.name.startswith("sf"):
                sf = int(sf_dir.name[2:])
                tbl_raw.update(extract_table_raw_features(args.parquet_root, ds_dir.name, sf))

    out_rows: list[dict[str, object]] = []
    for fold in args.folds:
        f_splits = splits_df[splits_df["fold"] == fold]
        train_q = set(f_splits[f_splits["role"] == "train"]["query_uid"])
        val_q = set(f_splits[f_splits["role"] == "val"]["query_uid"])
        test_q = set(f_splits[f_splits["role"] == "test"]["query_uid"])

        def _gather(qset: set[str], hw_filter: set[str]) -> tuple[list[dict], list[dict]]:
            ps, ls = [], []
            sub = labels_df[(labels_df["query_uid"].isin(qset)) & (labels_df["hw_id"].isin(hw_filter))]
            for _, row in sub.iterrows():
                key = (row["query_uid"], row["plan_id"], row["hw_id"], row["alloc_id"])
                if key in plan_index:
                    ps.append(plan_index[key])
                    ls.append(row.to_dict())
            return ps, ls

        tr_plans, tr_labels = _gather(train_q, {"source"})
        va_plans, va_labels = _gather(val_q, {"source"})
        te_plans, te_labels = _gather(test_q, {"source", "target"})

        if not tr_plans or not te_plans:
            raise RuntimeError(f"Fold {fold}: insufficient real collected plans (train={len(tr_plans)}, test={len(te_plans)})")

        # Fit Word2Vec and data autoencoder on TRAIN fold only
        w2v_cfg = model_cfg["word2vec"]
        w2v = train_word2vec(tr_plans, dim=int(w2v_cfg["dim"]), window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=seed)
        ae_cfg = model_cfg["data_ae"]
        ae, tbl_emb = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=seed)

        tr_batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in tr_plans])
        va_batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in va_plans]) if va_plans else None
        te_batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in te_plans])

        tr_y = np.array([float(r["actual_s"]) for r in tr_labels], dtype=np.float32)
        va_y = np.array([float(r["actual_s"]) for r in va_labels], dtype=np.float32) if va_labels else None

        model = build_base_model(feat_cfg, model_cfg)
        train_base_model(model, tr_batch, tr_y, va_batch, va_y, model_cfg=model_cfg, seed=seed)

        model_dir = Path(f"data/models/fold{fold}/li2024/seed{seed}")
        save_artifacts(model_dir, model, w2v, ae, tbl_emb, {"fold": fold, "seed": seed, "timestamp_utc": ts})

        model.eval()
        with torch.no_grad():
            pred_s = np.exp(np.clip(model(**te_batch).cpu().numpy(), -10.0, 12.0))
        actual_s = np.array([float(r["actual_s"]) for r in te_labels], dtype=np.float64)
        qe = q_error(pred_s, actual_s)
        re = abs_rel_error(pred_s, actual_s)

        for p_rec, l_rec, p_val, q_val, r_val in zip(te_plans, te_labels, pred_s, qe, re):
            out_rows.append(
                {
                    "run_id": run_id,
                    "timestamp_utc": ts,
                    "git_sha": sha,
                    "seed": seed,
                    "fold": fold,
                    "run_mode": l_rec["run_mode"],
                    "method": "li2024",
                    "dataset": p_rec["dataset"],
                    "sf": p_rec["sf"],
                    "split_group": f"{p_rec['dataset']}:{p_rec['template_id']}",
                    "query_uid": p_rec["query_uid"],
                    "plan_id": p_rec["plan_id"],
                    "hw_id": l_rec["hw_id"],
                    "alloc_id": l_rec["alloc_id"],
                    "actual_s": float(l_rec["actual_s"]),
                    "pred_s": float(p_val),
                    "q_error": float(q_val),
                    "abs_rel_error": float(r_val),
                    "status": l_rec["status"],
                }
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(out_rows)

    summary = summarize_predictions([r["pred_s"] for r in out_rows], [r["actual_s"] for r in out_rows])
    print("Exp1 summary:", summary)
    meta_path = args.out.with_suffix(".meta.json")
    write_json(
        meta_path,
        {
            "run_id": run_id,
            "command": " ".join(sys.argv),
            "inputs": {str(args.plans): sha256_file(args.plans), str(args.runs): sha256_file(args.runs), str(args.splits): sha256_file(args.splits)},
            "summary": summary,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
