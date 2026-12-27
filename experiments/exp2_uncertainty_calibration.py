"""Experiment 2: Uncertainty calibration (li2024, ensemble_raw, ensemble_cqr).

Exact CSV schema matches DATA_AND_SCHEMAS.md §5.
Requires real data/processed/{plans.jsonl,runs.parquet,splits.csv}. Does NOT mock Spark runs.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bd04.base_model.data_stats import extract_table_raw_features, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import git_sha, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.metrics.coverage import empirical_coverage, is_covered, log_width
from bd04.metrics.qerror import q_error
from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset
from bd04.uncertainty_model.train import (
    build_quantile_model,
    predict_ensemble,
    save_ensemble_member,
    train_quantile_member,
)

CSV_HEADER = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "dataset", "sf", "split_group", "query_uid", "plan_id",
    "hw_id", "alloc_id", "actual_s", "lower_s", "median_s", "upper_s",
    "q_error", "covered", "log_width", "epistemic_std", "guarantee", "status",
]


def _load_labels(runs_path: Path) -> pd.DataFrame:
    runs = pd.read_parquet(runs_path)
    return runs.groupby(["query_uid", "plan_id", "hw_id", "alloc_id"], as_index=False).agg(
        actual_s=("latency_s", "median"),
        status=("status", lambda s: "timeout" if (s == "timeout").any() else ("failed" if (s == "failed").any() else "ok")),
        run_mode=("run_mode", "first"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 2: uncertainty calibration")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--plans", type=Path, default=Path("data/processed/plans.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("data/processed/runs.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--parquet-root", type=Path, default=Path("data/parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/csv/exp2_uncertainty_calibration.csv"))
    args = parser.parse_args(argv)

    for p in (args.plans, args.runs, args.splits):
        if not p.exists():
            print(f"ERROR: Required experimental input missing: {p}. Run real Spark collection first.")
            return 1

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    base_seed = int(exp_cfg["seed"])
    n_members = int(model_cfg["ensemble"]["members"])
    target_cov = float(model_cfg["ensemble"]["coverage"])
    run_id = f"exp2-{utc_now_iso().replace(':', '').replace('-', '')}"
    sha = git_sha()
    ts = utc_now_iso()

    plans = read_jsonl(args.plans)
    labels_df = _load_labels(args.runs)
    splits_df = pd.read_csv(args.splits)
    plan_index = {(p["query_uid"], p["plan_id"], p["hw_id"], p["alloc_id"]): p for p in plans}

    tbl_raw: dict[str, np.ndarray] = {}
    for ds_dir in sorted(args.parquet_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        for sf_dir in sorted(ds_dir.iterdir()):
            if sf_dir.is_dir() and sf_dir.name.startswith("sf"):
                tbl_raw.update(extract_table_raw_features(args.parquet_root, ds_dir.name, int(sf_dir.name[2:])))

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
        if not tr_plans or not va_plans or not te_plans:
            raise RuntimeError(f"Fold {fold}: insufficient real collected plans")

        w2v_cfg = model_cfg["word2vec"]
        w2v = train_word2vec(tr_plans, dim=int(w2v_cfg["dim"]), window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
        ae_cfg = model_cfg["data_ae"]
        _, tbl_emb = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)

        tr_batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in tr_plans])
        va_batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in va_plans])
        te_batch = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in te_plans])

        tr_y = np.array([float(r["actual_s"]) for r in tr_labels], dtype=np.float32)
        va_y = np.array([float(r["actual_s"]) for r in va_labels], dtype=np.float32)
        te_y = np.array([float(r["actual_s"]) for r in te_labels], dtype=np.float64)

        # 1. Base model (li2024)
        base_model = build_base_model(feat_cfg, model_cfg)
        train_base_model(base_model, tr_batch, tr_y, va_batch, va_y, model_cfg=model_cfg, seed=base_seed)
        base_model.eval()
        with torch.no_grad():
            base_pred_s = np.exp(np.clip(base_model(**te_batch).cpu().numpy(), -10.0, 12.0))
        base_qe = q_error(base_pred_s, te_y)

        for p_rec, l_rec, p_val, q_val in zip(te_plans, te_labels, base_pred_s, base_qe):
            out_rows.append(
                {
                    "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                    "fold": fold, "run_mode": l_rec["run_mode"], "method": "li2024",
                    "dataset": p_rec["dataset"], "sf": p_rec["sf"],
                    "split_group": f"{p_rec['dataset']}:{p_rec['template_id']}",
                    "query_uid": p_rec["query_uid"], "plan_id": p_rec["plan_id"],
                    "hw_id": l_rec["hw_id"], "alloc_id": l_rec["alloc_id"],
                    "actual_s": float(l_rec["actual_s"]), "lower_s": "", "median_s": float(p_val),
                    "upper_s": "", "q_error": float(q_val), "covered": "", "log_width": "",
                    "epistemic_std": "", "guarantee": "", "status": l_rec["status"],
                }
            )

        # 2. Quantile deep ensemble (M=5, seeds 2026..2030)
        members = []
        for m_idx in range(n_members):
            m_seed = base_seed + m_idx
            m = build_quantile_model(feat_cfg, model_cfg)
            info = train_quantile_member(m, tr_batch, tr_y, va_batch, va_y, model_cfg=model_cfg, seed=m_seed)
            save_ensemble_member(Path(f"data/models/fold{fold}/ensemble/seed{m_seed}"), m, {"fold": fold, **info})
            members.append(m)

        va_q05, va_q50, va_q95, _ = predict_ensemble(members, va_batch)
        qhat, guarantee = fit_cqr_offset(np.log(np.maximum(va_y, 0.001)), va_q05, va_q95, coverage=target_cov)

        te_q05, te_q50, te_q95, te_epi = predict_ensemble(members, te_batch)
        for method_name, offset, g_flag in (("ensemble_raw", 0.0, ""), ("ensemble_cqr", qhat, str(guarantee).lower())):
            lo_s, med_s, hi_s = apply_cqr_intervals(te_q05, te_q50, te_q95, offset)
            qe = q_error(med_s, te_y)
            cov = is_covered(lo_s, hi_s, te_y)
            lw = log_width(lo_s, hi_s)
            for p_rec, l_rec, lo, med, hi, qv, cv, lwv, epv in zip(te_plans, te_labels, lo_s, med_s, hi_s, qe, cov, lw, te_epi):
                out_rows.append(
                    {
                        "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                        "fold": fold, "run_mode": l_rec["run_mode"], "method": method_name,
                        "dataset": p_rec["dataset"], "sf": p_rec["sf"],
                        "split_group": f"{p_rec['dataset']}:{p_rec['template_id']}",
                        "query_uid": p_rec["query_uid"], "plan_id": p_rec["plan_id"],
                        "hw_id": l_rec["hw_id"], "alloc_id": l_rec["alloc_id"],
                        "actual_s": float(l_rec["actual_s"]), "lower_s": float(lo), "median_s": float(med),
                        "upper_s": float(hi), "q_error": float(qv), "covered": bool(cv),
                        "log_width": float(lwv), "epistemic_std": float(epv),
                        "guarantee": g_flag, "status": l_rec["status"],
                    }
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(out_rows)

    df = pd.DataFrame(out_rows)
    for (ds, method), grp in df.groupby(["dataset", "method"]):
        if method == "li2024":
            continue
        cov = empirical_coverage(grp["lower_s"].astype(float), grp["upper_s"].astype(float), grp["actual_s"].astype(float))
        print(f"Exp2 coverage [{ds} | {method}]: {cov:.4f} (n={len(grp)})")

    write_json(
        args.out.with_suffix(".meta.json"),
        {
            "run_id": run_id,
            "command": " ".join(sys.argv),
            "inputs": {str(args.plans): sha256_file(args.plans), str(args.runs): sha256_file(args.runs), str(args.splits): sha256_file(args.splits)},
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
