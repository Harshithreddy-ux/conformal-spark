"""Stage 4: Guide additions — MC-Dropout, Grouped (Mondrian) Conformal, Structural Zero-Shot Quantile Baseline.

Evaluates on saved Stage 1/3 `data/models_v2/fold{0..4}/` splits (zero test leakage) across BOTH `S1_dev` (source)
and `T1_slow` (target), comparing interval width at equal 90% coverage (`equal_coverage_mean_log_width`).
Writes `results/csv/v2/stage4_uncertainty_baselines.csv` and `results/csv/v2/stage4_predictions.csv`.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from bd04.base_model.data_stats import load_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model
from bd04.common import config
from bd04.common.io import git_sha, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.metrics.coverage import empirical_coverage, is_covered, log_width
from bd04.metrics.qerror import q_error, summarize_predictions
from bd04.plan_extractor.labels import aggregate_plan_labels
from bd04.uncertainty_model.conformal import (
    apply_cqr_intervals,
    apply_mondrian_cqr_intervals,
    equal_coverage_mean_log_width,
    fit_cqr_offset,
    fit_mondrian_cqr_offsets,
    join_complexity_group,
)
from bd04.uncertainty_model.mc_dropout import predict_mc_dropout
from bd04.uncertainty_model.train import build_quantile_model, predict_ensemble
from bd04.uncertainty_model.zero_shot_baseline import ZeroShotQuantileBaseline, extract_structural_features

OUT_DIR = Path("results/csv/v2")
MODELS_DIR = Path("data/models_v2")
PLANS_PATH = Path("data/processed/plans_v2.jsonl")
RUNS_PATH = Path("data/processed/runs_v2.parquet")
SPLITS_PATH = Path("data/processed/splits_sf1.csv")


def _dedup_plans(plans: list[dict]) -> dict[tuple[str, str, str, str], dict]:
    idx: dict[tuple[str, str, str, str], dict] = {}
    for p in plans:
        key = (str(p["query_uid"]), str(p["plan_id"]), str(p["hw_id"]), str(p["alloc_id"]))
        if key not in idx:
            idx[key] = p
        else:
            om = sum(1 for n in idx[key]["nodes"] if float(n.get("est_rows", -1.0)) < 0)
            nm = sum(1 for n in p["nodes"] if float(n.get("est_rows", -1.0)) < 0)
            if nm < om:
                idx[key] = p
    return idx


def _gather(labels: pd.DataFrame, plan_index: dict, qset: set[str], hw_id: str, *, mode: str = "eval"):
    sub = labels[(labels["query_uid"].isin(qset)) & (labels["hw_id"] == hw_id)]
    if mode == "train":
        sub = sub[sub["train_eligible"]]
    elif mode == "calib":
        sub = sub[sub["calib_eligible"]]
    ps, ls = [], []
    for _, row in sub.iterrows():
        key = (row["query_uid"], row["plan_id"], row["hw_id"], row["alloc_id"])
        if key in plan_index:
            ps.append(plan_index[key])
            ls.append(row.to_dict())
    return ps, ls


def main() -> int:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    base_seed = int(exp_cfg["seed"])
    n_members = int(model_cfg["ensemble"]["members"])
    target_cov = float(model_cfg["ensemble"]["coverage"])
    quantiles = tuple(float(q) for q in model_cfg["ensemble"]["quantiles"])
    timeout_s = float(exp_cfg["timeout_s"])
    w2v_dim = int(model_cfg["word2vec"]["dim"])
    ae_dims = model_cfg["data_ae"]["dims"]

    plan_index = _dedup_plans(read_jsonl(PLANS_PATH))
    runs = pd.read_parquet(RUNS_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    labels = aggregate_plan_labels(runs, timeout_s_by_hw={"source": timeout_s, "target": timeout_s})
    avail_hws = sorted(runs["hw_id"].unique())
    print(f"Stage 4 evaluating hw_ids={avail_hws}")

    pred_rows: list[dict[str, object]] = []
    # Collect raw log quantiles per (hw, method) for exact equal-coverage width comparison
    log_store: dict[tuple[str, str], dict[str, list[float]]] = {}

    def _rec(hw: str, method: str, fold: int, ps, ls, q05, q50, q95, lo_s, med_s, hi_s, groups):
        ty = np.array([float(r["actual_s"]) for r in ls], dtype=np.float64)
        qe = q_error(med_s, ty)
        cv = is_covered(lo_s, hi_s, ty)
        lw = log_width(lo_s, hi_s)
        bucket = log_store.setdefault((hw, method), {"y": [], "q05": [], "q50": [], "q95": []})
        bucket["y"].extend(ty.tolist())
        bucket["q05"].extend(np.asarray(q05, float).tolist())
        bucket["q50"].extend(np.asarray(q50, float).tolist())
        bucket["q95"].extend(np.asarray(q95, float).tolist())
        for pr, lr, lo, med, hi, qv, ci, lwi, gr in zip(ps, ls, lo_s, med_s, hi_s, qe, cv, lw, groups):
            pred_rows.append({
                "fold": fold, "hw_id": hw, "method": method, "join_group": gr,
                "split_group": f"tpch:{pr['template_id']}", "query_uid": pr["query_uid"],
                "plan_id": pr["plan_id"], "actual_s": float(lr["actual_s"]),
                "lower_s": float(lo), "median_s": float(med), "upper_s": float(hi),
                "q_error": float(qv), "covered": bool(ci), "log_width": float(lwi),
                "status": lr["status"],
            })

    for fold in range(5):
        print(f"--- Stage 4 Fold {fold}/4 ---")
        f_sp = splits[splits["fold"] == fold]
        train_q = set(f_sp[f_sp["role"] == "train"]["query_uid"])
        val_q = set(f_sp[f_sp["role"] == "val"]["query_uid"])
        test_q = set(f_sp[f_sp["role"] == "test"]["query_uid"])

        tr_p, tr_l = _gather(labels, plan_index, train_q, "source", mode="train")
        va_p, va_l = _gather(labels, plan_index, val_q, "source", mode="calib")
        va_y = np.array([float(r["actual_s"]) for r in va_l], dtype=np.float64)
        va_y_log = np.log(np.maximum(va_y, 0.001))
        va_g = [join_complexity_group(p) for p in va_p]

        fold_dir = MODELS_DIR / f"fold{fold}"
        base_dir = fold_dir / "li2024" / f"seed{base_seed}"
        w2v = Word2Vec.load(str(base_dir / "w2v.model"))
        _, tbl_emb = load_data_ae(base_dir / "data_ae.pt", dims=ae_dims)
        base_m = build_base_model(feat_cfg, model_cfg)
        base_m.load_state_dict(torch.load(base_dir / "model.pt", map_location="cpu", weights_only=False))
        base_m.eval()

        members = []
        for m_idx in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            m.load_state_dict(torch.load(fold_dir / "ensemble" / f"seed{base_seed + m_idx}" / "model.pt", map_location="cpu", weights_only=False))
            m.eval()
            members.append(m)

        def _batch(ps: list[dict]) -> dict[str, torch.Tensor]:
            return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for p in ps])

        va_b = _batch(va_p)
        # 1) Ensemble CQR + Mondrian CQR (fit on source val)
        ev_q05, _, ev_q95, _ = predict_ensemble(members, va_b)
        ens_qh, _ = fit_cqr_offset(va_y_log, ev_q05, ev_q95, coverage=target_cov)
        mon_map, mon_glob = fit_mondrian_cqr_offsets(va_y_log, ev_q05, ev_q95, va_g, coverage=target_cov, min_group_size=10)

        # 2) MC-Dropout (T=30 stochastic passes on li2024 base model)
        mv_q05, _, mv_q95, _ = predict_mc_dropout(base_m, va_b, n_passes=30, seed=base_seed + fold, quantiles=quantiles)
        mc_qh, _ = fit_cqr_offset(va_y_log, mv_q05, mv_q95, coverage=target_cov)

        # 3) Structural zero-shot quantile baseline (HistGradientBoostingRegressor on source train only)
        X_tr = extract_structural_features(tr_p, feat_cfg)
        tr_y = np.array([float(r["actual_s"]) for r in tr_l], dtype=np.float64)
        zs_m = ZeroShotQuantileBaseline(quantiles=quantiles, seed=base_seed + fold).fit(X_tr, tr_y)
        X_va = extract_structural_features(va_p, feat_cfg)
        zv_q05, _, zv_q95 = zs_m.predict(X_va)
        zs_qh, _ = fit_cqr_offset(va_y_log, zv_q05, zv_q95, coverage=target_cov)

        for hw in avail_hws:
            te_p, te_l = _gather(labels, plan_index, test_q, hw, mode="eval")
            if not te_p:
                continue
            te_b = _batch(te_p)
            te_g = [join_complexity_group(p) for p in te_p]

            eq05, eq50, eq95, _ = predict_ensemble(members, te_b)
            _rec(hw, "ensemble_raw", fold, te_p, te_l, eq05, eq50, eq95, *apply_cqr_intervals(eq05, eq50, eq95, 0.0), te_g)
            _rec(hw, "ensemble_cqr", fold, te_p, te_l, eq05, eq50, eq95, *apply_cqr_intervals(eq05, eq50, eq95, ens_qh), te_g)
            mlo, mmed, mhi, _ = apply_mondrian_cqr_intervals(eq05, eq50, eq95, te_g, mon_map, mon_glob)
            _rec(hw, "ensemble_mondrian_cqr", fold, te_p, te_l, eq05, eq50, eq95, mlo, mmed, mhi, te_g)

            mq05, mq50, mq95, _ = predict_mc_dropout(base_m, te_b, n_passes=30, seed=base_seed + fold + 100, quantiles=quantiles)
            _rec(hw, "mc_dropout_raw", fold, te_p, te_l, mq05, mq50, mq95, *apply_cqr_intervals(mq05, mq50, mq95, 0.0), te_g)
            _rec(hw, "mc_dropout_cqr", fold, te_p, te_l, mq05, mq50, mq95, *apply_cqr_intervals(mq05, mq50, mq95, mc_qh), te_g)

            X_te = extract_structural_features(te_p, feat_cfg)
            zq05, zq50, zq95 = zs_m.predict(X_te)
            _rec(hw, "zero_shot_gbr_raw", fold, te_p, te_l, zq05, zq50, zq95, *apply_cqr_intervals(zq05, zq50, zq95, 0.0), te_g)
            _rec(hw, "zero_shot_gbr_cqr", fold, te_p, te_l, zq05, zq50, zq95, *apply_cqr_intervals(zq05, zq50, zq95, zs_qh), te_g)

    pred_df = pd.DataFrame(pred_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(OUT_DIR / "stage4_predictions.csv", index=False)

    sum_rows = []
    for (hw, method), g in pred_df.groupby(["hw_id", "method"]):
        s = summarize_predictions(g["median_s"].astype(float), g["actual_s"].astype(float))
        cov = empirical_coverage(g["lower_s"].astype(float), g["upper_s"].astype(float), g["actual_s"].astype(float))
        mlw = float(g["log_width"].astype(float).mean())
        b = log_store[(hw, method)]
        eq = equal_coverage_mean_log_width(b["y"], b["q05"], b["q50"], b["q95"], target_coverage=target_cov)
        yl = np.log(np.maximum(g["actual_s"].astype(float).to_numpy(), 0.001))
        pl = np.log(np.maximum(g["median_s"].astype(float).to_numpy(), 0.001))
        lr2 = 1.0 - float(np.sum((yl - pl) ** 2)) / max(float(np.sum((yl - yl.mean()) ** 2)), 1e-12)
        lcor = float(np.corrcoef(yl, pl)[0, 1]) if np.std(pl) > 1e-12 else 0.0
        sum_rows.append({
            "hw_id": hw, "method": method, "n_rows": int(len(g)),
            "med_qerror": round(s["median_qerror"], 4),
            "p90_qerror": round(s["p90_qerror"], 4),
            "raw_r2": round(s["r2"], 4), "raw_cor": round(s["pearson_cor"], 4),
            "log_r2": round(lr2, 4), "log_cor": round(lcor, 4),
            "coverage": round(cov, 4),
            "mean_log_width": round(mlw, 4),
            "eq_cov90_mean_log_width": round(eq["mean_log_width"], 4),
            "eq_cov90_achieved": round(eq["achieved_coverage"], 4),
            "eq_cov90_shift_log": round(eq["shift_log"], 4),
        })

    sum_df = pd.DataFrame(sum_rows).sort_values(["hw_id", "eq_cov90_mean_log_width"])
    sum_df.to_csv(OUT_DIR / "stage4_uncertainty_baselines.csv", index=False)
    write_json(OUT_DIR / "stage4_uncertainty_baselines.meta.json", {
        "timestamp_utc": utc_now_iso(), "git_sha": git_sha(),
        "note": "zero_shot_gbr is a lightweight structural tabular HistGradientBoostingRegressor quantile baseline, NOT a reproduction of any unopened GNN paper.",
        "equal_coverage_note": "eq_cov90_* is a post-hoc diagnostic additive shift matching 90% coverage for fair width comparison only.",
        "inputs": {str(PLANS_PATH): sha256_file(PLANS_PATH), str(RUNS_PATH): sha256_file(RUNS_PATH), str(SPLITS_PATH): sha256_file(SPLITS_PATH)},
    })
    print("\n=== Stage 4: Uncertainty Baselines & Equal-Coverage (90%) Width Comparison ===")
    print(sum_df.to_string(index=False))

    # Per-join-group coverage check for Mondrian vs Global CQR
    grp_rows = []
    for (hw, m, jg), g in pred_df[pred_df["method"].isin(["ensemble_cqr", "ensemble_mondrian_cqr"])].groupby(["hw_id", "method", "join_group"]):
        grp_rows.append({
            "hw_id": hw, "method": m, "join_group": jg, "n_rows": len(g),
            "coverage": round(float(g["covered"].astype(bool).mean()), 4),
            "mean_log_width": round(float(g["log_width"].astype(float).mean()), 4),
        })
    grp_df = pd.DataFrame(grp_rows).sort_values(["hw_id", "join_group", "method"])
    grp_df.to_csv(OUT_DIR / "stage4_mondrian_by_group.csv", index=False)
    print("\n=== Mondrian vs Global CQR by Join-Complexity Group ===")
    print(grp_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
