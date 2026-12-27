"""Experiment 3: Few-shot hardware adaptation (K in {0, 5, 10, 20}, plus target_only K=-1).

Exact CSV schema matches DATA_AND_SCHEMAS.md §5.
Requires real data/processed/{plans.jsonl,runs.parquet,splits.csv}. Does NOT mock Spark runs.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from bd04.base_model.data_stats import extract_table_raw_features, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import git_sha, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.few_shot_adapter.adapter import (
    adapt_few_shot_affine,
    adapt_few_shot_head,
    apply_affine_transform,
    assert_calib_only,
    save_adapted_artifact,
)
from bd04.metrics.coverage import is_covered
from bd04.metrics.qerror import q_error
from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset
from bd04.uncertainty_model.model import aggregate_ensemble_quantiles
from bd04.uncertainty_model.train import build_quantile_model, predict_ensemble, train_quantile_member

CSV_HEADER = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "K", "rep", "dataset", "sf", "split_group", "query_uid",
    "plan_id", "actual_s", "lower_s", "median_s", "upper_s", "q_error",
    "covered", "guarantee", "calib_collect_s", "adapt_time_s", "status",
]


def _load_labels(runs_path: Path) -> pd.DataFrame:
    runs = pd.read_parquet(runs_path)
    return runs.groupby(["query_uid", "plan_id", "hw_id", "alloc_id"], as_index=False).agg(
        actual_s=("latency_s", "median"),
        collect_s=("latency_s", "sum"),
        status=("status", lambda s: "timeout" if (s == "timeout").any() else ("failed" if (s == "failed").any() else "ok")),
        run_mode=("run_mode", "first"),
    )


def _plot_qerror_vs_k(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plot_df = df[df["K"].astype(int) >= 0].copy()
    for method, grp in plot_df.groupby("method"):
        meds = grp.groupby("K")["q_error"].median().sort_index()
        ax.plot(meds.index.astype(int), meds.values, marker="o", label=method)
    ax.set_xlabel("K (target calibration queries)")
    ax.set_ylabel("Median Q-error (target test)")
    ax.set_title("Exp3: Few-Shot Hardware Adaptation")
    ax.set_xticks([0, 5, 10, 20])
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 3: few-shot hardware adaptation")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 5, 10, 20])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--plans", type=Path, default=Path("data/processed/plans.jsonl"))
    parser.add_argument("--runs", type=Path, default=Path("data/processed/runs.parquet"))
    parser.add_argument("--splits", type=Path, default=Path("data/processed/splits.csv"))
    parser.add_argument("--parquet-root", type=Path, default=Path("data/parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/csv/exp3_few_shot_adaptation.csv"))
    parser.add_argument("--fig-out", type=Path, default=Path("results/figures/exp3_qerror_vs_k.png"))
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
    quantiles = tuple(float(q) for q in model_cfg["ensemble"]["quantiles"])
    aff_cfg = model_cfg["affine"]
    hd_cfg = model_cfg["head_finetune"]
    run_id = f"exp3-{utc_now_iso().replace(':', '').replace('-', '')}"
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

        def _gather(qset: set[str], hw_id: str) -> tuple[list[dict], list[dict]]:
            ps, ls = [], []
            sub = labels_df[(labels_df["query_uid"].isin(qset)) & (labels_df["hw_id"] == hw_id)]
            for _, row in sub.iterrows():
                key = (row["query_uid"], row["plan_id"], row["hw_id"], row["alloc_id"])
                if key in plan_index:
                    ps.append(plan_index[key])
                    ls.append(row.to_dict())
            return ps, ls

        tr_src_p, tr_src_l = _gather(train_q, "source")
        va_src_p, va_src_l = _gather(val_q, "source")
        te_tgt_p, te_tgt_l = _gather(test_q, "target")
        if not tr_src_p or not va_src_p or not te_tgt_p:
            raise RuntimeError(f"Fold {fold}: insufficient real collected plans")

        w2v_cfg = model_cfg["word2vec"]
        w2v = train_word2vec(tr_src_p, dim=int(w2v_cfg["dim"]), window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
        ae_cfg = model_cfg["data_ae"]
        _, tbl_emb = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)

        def _batch(ps: list[dict]) -> dict[str, torch.Tensor]:
            return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in ps])

        tr_src_b = _batch(tr_src_p)
        va_src_b = _batch(va_src_p)
        tr_src_y = np.array([float(r["actual_s"]) for r in tr_src_l], dtype=np.float32)
        va_src_y = np.array([float(r["actual_s"]) for r in va_src_l], dtype=np.float32)

        # Base li2024 on target test (K=0)
        base_m = build_base_model(feat_cfg, model_cfg)
        train_base_model(base_m, tr_src_b, tr_src_y, va_src_b, va_src_y, model_cfg=model_cfg, seed=base_seed)
        base_m.eval()

        # Source quantile ensemble
        src_members = []
        for m_idx in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            train_quantile_member(m, tr_src_b, tr_src_y, va_src_b, va_src_y, model_cfg=model_cfg, seed=base_seed + m_idx)
            src_members.append(m)

        va_q05, _, va_q95, _ = predict_ensemble(src_members, va_src_b)
        qhat_src, g_src = fit_cqr_offset(np.log(np.maximum(va_src_y, 0.001)), va_q05, va_q95, coverage=target_cov)

        # Target-only baseline (K=-1)
        tr_tgt_p, tr_tgt_l = _gather(train_q, "target")
        va_tgt_p, va_tgt_l = _gather(val_q, "target")
        tgt_only_collect_s = float(sum(r["collect_s"] for r in tr_tgt_l + va_tgt_l))
        tgt_members = []
        qhat_to, g_to = qhat_src, False
        if tr_tgt_p and va_tgt_p:
            tr_tgt_b, va_tgt_b = _batch(tr_tgt_p), _batch(va_tgt_p)
            tr_tgt_y = np.array([float(r["actual_s"]) for r in tr_tgt_l], dtype=np.float32)
            va_tgt_y = np.array([float(r["actual_s"]) for r in va_tgt_l], dtype=np.float32)
            for m_idx in range(n_members):
                m = build_quantile_model(feat_cfg, model_cfg)
                train_quantile_member(m, tr_tgt_b, tr_tgt_y, va_tgt_b, va_tgt_y, model_cfg=model_cfg, seed=base_seed + m_idx)
                tgt_members.append(m)
            vt_q05, _, vt_q95, _ = predict_ensemble(tgt_members, va_tgt_b)
            qhat_to, g_to = fit_cqr_offset(np.log(np.maximum(va_tgt_y, 0.001)), vt_q05, vt_q95, coverage=target_cov)

        # Evaluate per dataset
        for ds in sorted({p["dataset"] for p in te_tgt_p}):
            idx_te = [i for i, p in enumerate(te_tgt_p) if p["dataset"] == ds]
            ds_te_p = [te_tgt_p[i] for i in idx_te]
            ds_te_l = [te_tgt_l[i] for i in idx_te]
            ds_te_b = _batch(ds_te_p)
            ds_te_y = np.array([float(r["actual_s"]) for r in ds_te_l], dtype=np.float64)

            def _emit(method: str, K: int, rep: int, lo_s, med_s, hi_s, guarantee, collect_s: float, adapt_s: float):
                qe = q_error(med_s, ds_te_y)
                cov = is_covered(lo_s, hi_s, ds_te_y) if lo_s is not None else [None] * len(ds_te_y)
                for p_rec, l_rec, lo, med, hi, qv, cv in zip(ds_te_p, ds_te_l, lo_s if lo_s is not None else [""] * len(ds_te_y), med_s, hi_s if hi_s is not None else [""] * len(ds_te_y), qe, cov):
                    out_rows.append(
                        {
                            "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                            "fold": fold, "run_mode": l_rec["run_mode"], "method": method,
                            "K": K, "rep": rep, "dataset": ds, "sf": p_rec["sf"],
                            "split_group": f"{p_rec['dataset']}:{p_rec['template_id']}",
                            "query_uid": p_rec["query_uid"], "plan_id": p_rec["plan_id"],
                            "actual_s": float(l_rec["actual_s"]),
                            "lower_s": "" if lo == "" else float(lo),
                            "median_s": float(med),
                            "upper_s": "" if hi == "" else float(hi),
                            "q_error": float(qv),
                            "covered": "" if cv is None else bool(cv),
                            "guarantee": "" if guarantee == "" else str(guarantee).lower(),
                            "calib_collect_s": float(collect_s), "adapt_time_s": float(adapt_s),
                            "status": l_rec["status"],
                        }
                    )

            # li2024 (K=0)
            with torch.no_grad():
                b_pred = np.exp(np.clip(base_m(**ds_te_b).cpu().numpy(), -10.0, 12.0))
            _emit("li2024", 0, 0, None, b_pred, None, "", 0.0, 0.0)

            # zero_shot (K=0)
            zs_q05, zs_q50, zs_q95, _ = predict_ensemble(src_members, ds_te_b)
            zs_lo, zs_med, zs_hi = apply_cqr_intervals(zs_q05, zs_q50, zs_q95, qhat_src)
            _emit("zero_shot", 0, 0, zs_lo, zs_med, zs_hi, g_src, 0.0, 0.0)

            # target_only (K=-1)
            if tgt_members:
                to_q05, to_q50, to_q95, _ = predict_ensemble(tgt_members, ds_te_b)
                to_lo, to_med, to_hi = apply_cqr_intervals(to_q05, to_q50, to_q95, qhat_to)
                _emit("target_only", -1, 0, to_lo, to_med, to_hi, g_to, tgt_only_collect_s, 0.0)

            # Few-shot K in {5, 10, 20}
            ds_calib_splits = f_splits[(f_splits["dataset"] == ds) & (f_splits["role"] == "calib_pool")]
            allowed_calib = set(ds_calib_splits["query_uid"])
            for K in [k for k in args.ks if k > 0]:
                for rep in range(args.reps):
                    rep_df = ds_calib_splits[(ds_calib_splits["calib_rep"] == rep) & (ds_calib_splits["calib_rank"].notna())]
                    chosen_q = set(rep_df[rep_df["calib_rank"].astype(int) <= K]["query_uid"])
                    assert_calib_only(list(chosen_q), allowed_calib)
                    c_p, c_l = _gather(chosen_q, "target")
                    if not c_p:
                        continue
                    c_b = _batch(c_p)
                    c_y_log = np.log(np.maximum([float(r["actual_s"]) for r in c_l], 0.001))
                    c_uids = [p["query_uid"] for p in c_p]
                    collect_s = float(sum(r["collect_s"] for r in c_l))

                    c_q05, c_q50, c_q95, _ = predict_ensemble(src_members, c_b)
                    aff = adapt_few_shot_affine(
                        c_q05, c_q50, c_q95, c_y_log, c_uids, qhat_src,
                        lambda_a=float(aff_cfg["lambda_a"]), lambda_b=float(aff_cfg["lambda_b"]), coverage=target_cov,
                    )
                    save_adapted_artifact(aff, f"data/models/fold{fold}/adapted/few_shot_affine_{ds}_K{K}_r{rep}.pt")
                    aq05, aq50, aq95 = apply_affine_transform(zs_q05, zs_q50, zs_q95, aff["a"], aff["b"])
                    alo, amed, ahi = apply_cqr_intervals(aq05, aq50, aq95, aff["qhat"])
                    _emit("few_shot_affine", K, rep, alo, amed, ahi, aff["guarantee"], collect_s, aff["adapt_time_s"])

                    hd = adapt_few_shot_head(
                        src_members, c_b, c_y_log, c_uids, qhat_src,
                        lr=float(hd_cfg["lr"]), steps=int(hd_cfg["steps"]), l2sp=float(hd_cfg["l2sp"]),
                        quantiles=quantiles, coverage=target_cov,
                    )
                    save_adapted_artifact(hd, f"data/models/fold{fold}/adapted/few_shot_head_{ds}_K{K}_r{rep}.pt")
                    h_preds = []
                    for m, h_state in zip(src_members, hd["head_states"]):
                        m_copy = build_quantile_model(feat_cfg, model_cfg)
                        m_copy.encoder.load_state_dict(m.encoder.state_dict())
                        m_copy.head.load_state_dict(h_state)
                        m_copy.eval()
                        with torch.no_grad():
                            hq05, hq50, hq95 = m_copy(**ds_te_b)
                            h_preds.append((hq05.numpy(), hq50.numpy(), hq95.numpy()))
                    hq05_m, hq50_m, hq95_m, _ = aggregate_ensemble_quantiles(h_preds)
                    hlo, hmed, hhi = apply_cqr_intervals(hq05_m, hq50_m, hq95_m, hd["qhat"])
                    _emit("few_shot_head", K, rep, hlo, hmed, hhi, hd["guarantee"], collect_s, hd["adapt_time_s"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        writer.writeheader()
        writer.writerows(out_rows)
    _plot_qerror_vs_k(pd.DataFrame(out_rows), args.fig_out)
    write_json(
        args.out.with_suffix(".meta.json"),
        {
            "run_id": run_id, "command": " ".join(sys.argv),
            "inputs": {str(args.plans): sha256_file(args.plans), str(args.runs): sha256_file(args.runs), str(args.splits): sha256_file(args.splits)},
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
