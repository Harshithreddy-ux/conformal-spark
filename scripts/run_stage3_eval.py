"""Stage 3: Full v2 evaluation on S1_dev + T1_slow (exp1-exp3, reverse test, per-template coverage, exp5).

Preserves old `results/csv/` untouched; writes strictly to `results/csv/v2/`.
Strictly uses `aggregate_plan_labels` (failed excluded from train/calib, kept in eval; timeout kept as censored lower bound).
Supports:
  --phase forward : Evaluate saved `data/models_v2/` (S1_dev -> T1_slow), fit LEAP-style, run exp3 (K=0,5,10,20 x 5 reps; K=50 explicitly skipped), write exp2_coverage_per_template.csv
  --phase reverse : Train fresh 5-fold ensembles on T1_slow and adapt to S1_dev (slow-to-fast)
  --phase exp5    : Run Wilcoxon/Holm/bootstrap ablations across exp2, exp3, reverse, and (if present) live exp4
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from bd04.base_model.data_stats import extract_table_raw_features, load_data_ae, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, save_artifacts, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import git_sha, read_json, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.few_shot_adapter.adapter import (
    adapt_few_shot_affine,
    adapt_few_shot_head,
    apply_affine_transform,
    assert_calib_only,
)
from bd04.leap_comparator.train import build_leap_model, train_leap_model
from bd04.metrics.coverage import empirical_coverage, is_covered, log_width
from bd04.metrics.qerror import abs_rel_error, q_error, summarize_predictions
from bd04.metrics.stats_tests import holm_correct, paired_bootstrap_ci, paired_wilcoxon_test
from bd04.plan_extractor.labels import aggregate_plan_labels
from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset
from bd04.uncertainty_model.train import (
    build_quantile_model,
    predict_ensemble,
    save_ensemble_member,
    train_quantile_member,
)

OUT_DIR = Path("results/csv/v2")
PLANS_PATH = Path("data/processed/plans_v2.jsonl")
RUNS_PATH = Path("data/processed/runs_v2.parquet")
SPLITS_PATH = Path("data/processed/splits_sf1.csv")

EXP1_HDR = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "dataset", "sf", "split_group", "query_uid", "plan_id",
    "hw_id", "alloc_id", "actual_s", "pred_s", "q_error", "abs_rel_error", "status",
]
EXP2_HDR = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "dataset", "sf", "split_group", "query_uid", "plan_id",
    "hw_id", "alloc_id", "actual_s", "lower_s", "median_s", "upper_s",
    "q_error", "covered", "log_width", "epistemic_std", "guarantee", "status",
]
EXP3_HDR = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "method", "K", "rep", "dataset", "sf", "split_group", "query_uid",
    "plan_id", "actual_s", "lower_s", "median_s", "upper_s", "q_error",
    "covered", "guarantee", "calib_collect_s", "adapt_time_s", "status",
]
EXP5_HDR = [
    "run_id", "timestamp_utc", "git_sha", "seed", "fold", "run_mode",
    "row_type", "comparison", "method_a", "method_b", "rule_a", "rule_b",
    "K_a", "K_b", "dataset", "hw_id", "metric", "value_a", "value_b",
    "diff", "ci_low", "ci_high", "n_pairs", "test_name", "statistic",
    "p_value", "p_holm", "effect_size",
]


def _write_csv(path: Path, header: list[str], rows: list[dict[str, object]], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    write_json(path.with_suffix(".meta.json"), meta)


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


def _select_k_queries(f_sp: pd.DataFrame, k: int, rep: int) -> tuple[set[str], set[str]]:
    cp = f_sp[(f_sp["role"] == "calib_pool") & (f_sp["calib_rep"] == rep)].sort_values("calib_rank")
    allowed = set(cp["query_uid"])
    chosen = set(cp.head(k)["query_uid"])
    return chosen, allowed


def _summarize_exp3(rows: list[dict[str, object]], out_path: Path) -> None:
    df = pd.DataFrame(rows)
    if df.empty:
        return
    # Per-(method, K, rep) summary, then mean & SD across reps
    rep_stats = []
    for (m, k, rep), g in df.groupby(["method", "K", "rep"]):
        s = summarize_predictions(g["median_s"].astype(float), g["actual_s"].astype(float))
        cov = empirical_coverage(g["lower_s"].astype(float), g["upper_s"].astype(float), g["actual_s"].astype(float))
        lw = float(np.mean(np.log(np.maximum(g["upper_s"].astype(float), 1e-12) / np.maximum(g["lower_s"].astype(float), 1e-12))))
        gf = float(np.mean([str(x).lower() == "true" for x in g["guarantee"]]))
        rep_stats.append({
            "method": m, "K": int(k), "rep": int(rep),
            "n_rows": len(g),
            "med_qerror": s["median_qerror"],
            "p90_qerror": s["p90_qerror"],
            "raw_r2": s["r2"],
            "raw_cor": s["pearson_cor"],
            "coverage": cov,
            "mean_log_width": lw,
            "guarantee_frac": gf,
            "mean_adapt_s": float(g["adapt_time_s"].astype(float).mean()),
            "mean_calib_collect_s": float(g["calib_collect_s"].astype(float).mean()),
        })
    rdf = pd.DataFrame(rep_stats)
    agg_rows = []
    for (m, k), g in rdf.groupby(["method", "K"]):
        def _msd(col: str) -> tuple[float, float]:
            vals = g[col].to_numpy(dtype=float)
            return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        qm, qs = _msd("med_qerror")
        p90m, p90s = _msd("p90_qerror")
        r2m, r2s = _msd("raw_r2")
        corm, cors = _msd("raw_cor")
        cm, cs = _msd("coverage")
        wm, ws = _msd("mean_log_width")
        agg_rows.append({
            "method": m, "K": int(k), "n_reps": len(g),
            "med_qerror_mean": round(qm, 4), "med_qerror_sd": round(qs, 4),
            "p90_qerror_mean": round(p90m, 4), "p90_qerror_sd": round(p90s, 4),
            "raw_r2_mean": round(r2m, 4), "raw_r2_sd": round(r2s, 4),
            "raw_cor_mean": round(corm, 4), "raw_cor_sd": round(cors, 4),
            "coverage_mean": round(cm, 4), "coverage_sd": round(cs, 4),
            "mean_log_width_mean": round(wm, 4), "mean_log_width_sd": round(ws, 4),
            "guarantee_frac": round(float(g["guarantee_frac"].mean()), 4),
            "mean_adapt_s": round(float(g["mean_adapt_s"].mean()), 4),
            "mean_calib_collect_s": round(float(g["mean_calib_collect_s"].mean()), 2),
        })
    pd.DataFrame(agg_rows).sort_values(["method", "K"]).to_csv(out_path, index=False)


def _run_adaptation_direction(
    *,
    src_hw: str,
    tgt_hw: str,
    models_dir: Path,
    reuse_source_models: bool,
    direction_label: str,
    out_prefix: str,
) -> int:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    base_seed = int(exp_cfg["seed"])
    n_members = int(model_cfg["ensemble"]["members"])
    target_cov = float(model_cfg["ensemble"]["coverage"])
    quantiles = tuple(float(q) for q in model_cfg["ensemble"]["quantiles"])
    max_epochs = int(model_cfg["train"]["max_epochs"])
    timeout_s = float(exp_cfg["timeout_s"])
    w2v_cfg = model_cfg["word2vec"]
    ae_cfg = model_cfg["data_ae"]
    aff_cfg = model_cfg["affine"]
    hd_cfg = model_cfg["head_finetune"]
    w2v_dim = int(w2v_cfg["dim"])

    plan_index = _dedup_plans(read_jsonl(PLANS_PATH))
    runs = pd.read_parquet(RUNS_PATH)
    splits = pd.read_csv(SPLITS_PATH)
    labels = aggregate_plan_labels(runs, timeout_s_by_hw={"source": timeout_s, "target": timeout_s})

    # Check K=50 feasibility explicitly
    pool_sizes = [int(splits[(splits["fold"] == f) & (splits["role"] == "calib_pool") & (splits["calib_rep"] == 0)].shape[0]) for f in range(5)]
    requested_ks = [0, 5, 10, 20, 50]
    feasible_ks = [k for k in requested_ks if k == 0 or k <= min(pool_sizes)]
    skipped_ks = [k for k in requested_ks if k not in feasible_ks]
    print(f"[{direction_label}] calib_pool per fold: {pool_sizes} | feasible K={feasible_ks} | skipped K={skipped_ks} (pool < K)")

    tbl_raw = extract_table_raw_features(Path("data/parquet"), "tpch", 1)
    ts = utc_now_iso()
    sha = git_sha()
    run_id = f"stage3-{direction_label}-{ts.replace(':', '').replace('-', '')}"
    common_inputs = {
        str(PLANS_PATH): sha256_file(PLANS_PATH),
        str(RUNS_PATH): sha256_file(RUNS_PATH),
        str(SPLITS_PATH): sha256_file(SPLITS_PATH),
    }

    exp1_rows: list[dict[str, object]] = []
    exp2_rows: list[dict[str, object]] = []
    exp3_rows: list[dict[str, object]] = []

    for fold in range(5):
        print(f"\n--- [{direction_label}] Fold {fold}/4 ---")
        f_sp = splits[splits["fold"] == fold]
        train_q = set(f_sp[f_sp["role"] == "train"]["query_uid"])
        val_q = set(f_sp[f_sp["role"] == "val"]["query_uid"])
        test_q = set(f_sp[f_sp["role"] == "test"]["query_uid"])
        cal_all_q = set(f_sp[f_sp["role"] == "calib_pool"]["query_uid"])

        tr_src_p, tr_src_l = _gather(labels, plan_index, train_q, src_hw, mode="train")
        va_src_p, va_src_l = _gather(labels, plan_index, val_q, src_hw, mode="calib")
        te_src_p, te_src_l = _gather(labels, plan_index, test_q, src_hw, mode="eval")
        te_tgt_p, te_tgt_l = _gather(labels, plan_index, test_q, tgt_hw, mode="eval")
        cp_tgt_p_tr, cp_tgt_l_tr = _gather(labels, plan_index, cal_all_q, tgt_hw, mode="train")

        if not tr_src_p or not va_src_p or not te_tgt_p:
            raise RuntimeError(f"[{direction_label}] Fold {fold}: missing plans (tr={len(tr_src_p)}, va={len(va_src_p)}, te_tgt={len(te_tgt_p)})")

        fold_dir = models_dir / f"fold{fold}"
        base_dir = fold_dir / "li2024" / f"seed{base_seed}"
        ens_dir = fold_dir / "ensemble"

        if reuse_source_models and (base_dir / "model.pt").exists() and (ens_dir / f"seed{base_seed}" / "model.pt").exists():
            w2v = Word2Vec.load(str(base_dir / "w2v.model"))
            _, tbl_emb = load_data_ae(base_dir / "data_ae.pt", dims=ae_cfg["dims"])
            base_m = build_base_model(feat_cfg, model_cfg)
            base_m.load_state_dict(torch.load(base_dir / "model.pt", map_location="cpu", weights_only=False))
            base_m.eval()
            members = []
            for m_idx in range(n_members):
                m = build_quantile_model(feat_cfg, model_cfg)
                m.load_state_dict(torch.load(ens_dir / f"seed{base_seed + m_idx}" / "model.pt", map_location="cpu", weights_only=False))
                m.eval()
                members.append(m)
            def _batch(ps: list[dict]) -> dict[str, torch.Tensor]:
                return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for p in ps])
            va_src_b = _batch(va_src_p)
            va_src_y = np.array([float(r["actual_s"]) for r in va_src_l], dtype=np.float32)
            tr_src_b = _batch(tr_src_p)
            tr_src_y = np.array([float(r["actual_s"]) for r in tr_src_l], dtype=np.float32)
        else:
            w2v = train_word2vec(tr_src_p, dim=w2v_dim, window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
            ae, tbl_emb = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)
            def _batch(ps: list[dict]) -> dict[str, torch.Tensor]:
                return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for p in ps])
            tr_src_b, va_src_b = _batch(tr_src_p), _batch(va_src_p)
            tr_src_y = np.array([float(r["actual_s"]) for r in tr_src_l], dtype=np.float32)
            va_src_y = np.array([float(r["actual_s"]) for r in va_src_l], dtype=np.float32)
            tr_cens = np.array([bool(r["is_censored"]) for r in tr_src_l], dtype=bool)
            va_cens = np.array([bool(r["is_censored"]) for r in va_src_l], dtype=bool)

            base_m = build_base_model(feat_cfg, model_cfg)
            b_info = train_base_model(base_m, tr_src_b, tr_src_y, va_src_b, va_src_y, model_cfg=model_cfg, seed=base_seed, max_epochs_override=max_epochs, train_is_censored=tr_cens)
            save_artifacts(base_dir, base_m, w2v, ae, tbl_emb, {"fold": fold, "seed": base_seed, "src_hw": src_hw, "epochs_run": b_info["epochs_run"]})
            members = []
            for m_idx in range(n_members):
                ms = base_seed + m_idx
                m = build_quantile_model(feat_cfg, model_cfg)
                info = train_quantile_member(m, tr_src_b, tr_src_y, va_src_b, va_src_y, model_cfg=model_cfg, seed=ms, max_epochs_override=max_epochs, train_is_censored=tr_cens, val_is_censored=va_cens)
                save_ensemble_member(ens_dir / f"seed{ms}", m, {"fold": fold, **info})
                members.append(m)

        # Train & save LEAP-style pairwise comparator for live exp4
        leap_path = fold_dir / "leap_style" / "model.pt"
        if direction_label == "forward" and not leap_path.exists():
            lm = build_leap_model(feat_cfg, model_cfg)
            l_info = train_leap_model(lm, tr_src_b, [p["query_uid"] for p in tr_src_p], tr_src_y, model_cfg=model_cfg, seed=base_seed, max_epochs_override=min(max_epochs, 80))
            leap_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(lm.state_dict(), leap_path)
            write_json(leap_path.parent / "meta.json", l_info)
            print(f"  trained leap_style: {l_info}")

        # Source CQR offset
        vq05, _, vq95, _ = predict_ensemble(members, va_src_b)
        qhat_src, g_src = fit_cqr_offset(np.log(np.maximum(va_src_y, 0.001)), vq05, vq95, coverage=target_cov)

        # Forward exp1/exp2 rows for BOTH source and target (zero-shot)
        if direction_label == "forward":
            for hw_name, ps, ls in ((src_hw, te_src_p, te_src_l), (tgt_hw, te_tgt_p, te_tgt_l)):
                tb = _batch(ps)
                ty = np.array([float(r["actual_s"]) for r in ls], dtype=np.float64)
                with torch.no_grad():
                    bp = np.exp(np.clip(base_m(**tb).cpu().numpy(), -10.0, 12.0))
                bqe = q_error(bp, ty)
                bre = abs_rel_error(bp, ty)
                for pr, lr, pv, qv, rv in zip(ps, ls, bp, bqe, bre):
                    exp1_rows.append({
                        "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                        "fold": fold, "run_mode": lr["run_mode"], "method": "li2024",
                        "dataset": "tpch", "sf": 1, "split_group": f"tpch:{pr['template_id']}",
                        "query_uid": pr["query_uid"], "plan_id": pr["plan_id"],
                        "hw_id": hw_name, "alloc_id": lr["alloc_id"],
                        "actual_s": float(lr["actual_s"]), "pred_s": float(pv),
                        "q_error": float(qv), "abs_rel_error": float(rv), "status": lr["status"],
                    })
                    exp2_rows.append({
                        "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                        "fold": fold, "run_mode": lr["run_mode"], "method": "li2024",
                        "dataset": "tpch", "sf": 1, "split_group": f"tpch:{pr['template_id']}",
                        "query_uid": pr["query_uid"], "plan_id": pr["plan_id"],
                        "hw_id": hw_name, "alloc_id": lr["alloc_id"],
                        "actual_s": float(lr["actual_s"]), "lower_s": "", "median_s": float(pv),
                        "upper_s": "", "q_error": float(qv), "covered": "", "log_width": "",
                        "epistemic_std": "", "guarantee": "", "status": lr["status"],
                    })
                q05, q50, q95, epi = predict_ensemble(members, tb)
                for mname, off, gf in (("ensemble_raw", 0.0, ""), ("ensemble_cqr", qhat_src, str(g_src).lower())):
                    lo_s, med_s, hi_s = apply_cqr_intervals(q05, q50, q95, off)
                    qe = q_error(med_s, ty)
                    cv = is_covered(lo_s, hi_s, ty)
                    lw = log_width(lo_s, hi_s)
                    for pr, lr, lo, med, hi, qv, cov_i, lw_i, ep_i in zip(ps, ls, lo_s, med_s, hi_s, qe, cv, lw, epi):
                        exp2_rows.append({
                            "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                            "fold": fold, "run_mode": lr["run_mode"], "method": mname,
                            "dataset": "tpch", "sf": 1, "split_group": f"tpch:{pr['template_id']}",
                            "query_uid": pr["query_uid"], "plan_id": pr["plan_id"],
                            "hw_id": hw_name, "alloc_id": lr["alloc_id"],
                            "actual_s": float(lr["actual_s"]), "lower_s": float(lo), "median_s": float(med),
                            "upper_s": float(hi), "q_error": float(qv), "covered": bool(cov_i),
                            "log_width": float(lw_i), "epistemic_std": float(ep_i), "guarantee": gf, "status": lr["status"],
                        })

        # Exp3: evaluate on target test queries
        te_tgt_b = _batch(te_tgt_p)
        te_tgt_y = np.array([float(r["actual_s"]) for r in te_tgt_l], dtype=np.float64)
        te_q05, te_q50, te_q95, _ = predict_ensemble(members, te_tgt_b)

        def _append_exp3(method: str, k_val: int, rep: int, lo_s, med_s, hi_s, gf: str, col_s: float, ad_s: float):
            qe = q_error(med_s, te_tgt_y)
            cv = is_covered(lo_s, hi_s, te_tgt_y)
            for pr, lr, lo, med, hi, qv, cov_i in zip(te_tgt_p, te_tgt_l, lo_s, med_s, hi_s, qe, cv):
                exp3_rows.append({
                    "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                    "fold": fold, "run_mode": lr["run_mode"], "method": method,
                    "K": k_val, "rep": rep, "dataset": "tpch", "sf": 1,
                    "split_group": f"tpch:{pr['template_id']}", "query_uid": pr["query_uid"],
                    "plan_id": pr["plan_id"], "actual_s": float(lr["actual_s"]),
                    "lower_s": float(lo), "median_s": float(med), "upper_s": float(hi),
                    "q_error": float(qv), "covered": bool(cov_i), "guarantee": gf,
                    "calib_collect_s": float(col_s), "adapt_time_s": float(ad_s), "status": lr["status"],
                })

        # Zero-shot (K=0)
        z_lo, z_med, z_hi = apply_cqr_intervals(te_q05, te_q50, te_q95, qhat_src)
        _append_exp3("zero_shot", 0, 0, z_lo, z_med, z_hi, str(g_src).lower(), 0.0, 0.0)

        # Target-only comparator (K=-1): train fresh ensemble strictly on calib_pool target queries
        to_t0 = time.perf_counter()
        if len(cp_tgt_p_tr) >= 10:
            cp_uids = sorted({p["query_uid"] for p in cp_tgt_p_tr})
            split_i = max(1, int(0.8 * len(cp_uids)))
            to_tr_q = set(cp_uids[:split_i])
            to_va_q = set(cp_uids[split_i:]) or set(cp_uids[-2:])
            to_tr_p = [p for p in cp_tgt_p_tr if p["query_uid"] in to_tr_q]
            to_tr_y = np.array([float(l["actual_s"]) for p, l in zip(cp_tgt_p_tr, cp_tgt_l_tr) if p["query_uid"] in to_tr_q], dtype=np.float32)
            to_va_p = [p for p in cp_tgt_p_tr if p["query_uid"] in to_va_q]
            to_va_y = np.array([float(l["actual_s"]) for p, l in zip(cp_tgt_p_tr, cp_tgt_l_tr) if p["query_uid"] in to_va_q], dtype=np.float32)
            to_tr_b, to_va_b = _batch(to_tr_p), _batch(to_va_p)
            to_col_s = float(runs[(runs["hw_id"] == tgt_hw) & (runs["query_uid"].isin(cal_all_q))]["latency_s"].sum())
            to_members = []
            for m_idx in range(n_members):
                m = build_quantile_model(feat_cfg, model_cfg)
                train_quantile_member(m, to_tr_b, to_tr_y, to_va_b, to_va_y, model_cfg=model_cfg, seed=base_seed + 100 + m_idx, max_epochs_override=min(max_epochs, 80))
                to_members.append(m)
            tv_q05, _, tv_q95, _ = predict_ensemble(to_members, to_va_b)
            to_qh, to_g = fit_cqr_offset(np.log(np.maximum(to_va_y, 0.001)), tv_q05, tv_q95, coverage=target_cov)
            tt_q05, tt_q50, tt_q95, _ = predict_ensemble(to_members, te_tgt_b)
            to_lo, to_med, to_hi = apply_cqr_intervals(tt_q05, tt_q50, tt_q95, to_qh)
            _append_exp3("target_only", -1, 0, to_lo, to_med, to_hi, str(to_g).lower(), to_col_s, time.perf_counter() - to_t0)

        # Few-shot adaptation: K in {5, 10, 20} x rep 0..4
        saved_aff_k10 = None
        for k_val in [k for k in feasible_ks if k > 0]:
            for rep in range(5):
                chosen_q, allowed_q = _select_k_queries(f_sp, k_val, rep)
                cp_p, cp_l = _gather(labels, plan_index, chosen_q, tgt_hw, mode="calib")
                if not cp_p:
                    continue
                c_uids = [p["query_uid"] for p in cp_p]
                assert_calib_only(c_uids, allowed_q)
                col_s = float(runs[(runs["hw_id"] == tgt_hw) & (runs["query_uid"].isin(chosen_q))]["latency_s"].sum())
                cp_b = _batch(cp_p)
                cp_y_log = np.log(np.maximum(np.array([float(r["actual_s"]) for r in cp_l], dtype=np.float64), 0.001))
                cq05, cq50, cq95, _ = predict_ensemble(members, cp_b)

                # Affine ridge (primary)
                aff = adapt_few_shot_affine(
                    cq05, cq50, cq95, cp_y_log, c_uids, qhat_src,
                    lambda_a=float(aff_cfg["lambda_a"]), lambda_b=float(aff_cfg["lambda_b"]), coverage=target_cov,
                )
                aq05, aq50, aq95 = apply_affine_transform(te_q05, te_q50, te_q95, aff["a"], aff["b"])
                a_lo, a_med, a_hi = apply_cqr_intervals(aq05, aq50, aq95, aff["qhat"])
                _append_exp3("few_shot_affine", k_val, rep, a_lo, a_med, a_hi, str(aff["guarantee"]).lower(), col_s, aff["adapt_time_s"])
                if k_val == 10 and rep == 0:
                    saved_aff_k10 = {"a": float(aff["a"]), "b": float(aff["b"]), "qhat": float(aff["qhat"]), "guarantee": bool(aff["guarantee"])}

                # Head fine-tuning (encoder frozen)
                hd = adapt_few_shot_head(
                    members, cp_b, cp_y_log, c_uids, qhat_src,
                    lr=float(hd_cfg["lr"]), steps=int(hd_cfg["steps"]), l2sp=float(hd_cfg["l2sp"]),
                    quantiles=quantiles, coverage=target_cov,
                )
                import copy as _copy
                ad_members = []
                for m_src, h_sd in zip(members, hd["head_states"]):
                    mc = _copy.deepcopy(m_src)
                    mc.head.load_state_dict(h_sd)
                    mc.eval()
                    ad_members.append(mc)
                hq05, hq50, hq95, _ = predict_ensemble(ad_members, te_tgt_b)
                h_lo, h_med, h_hi = apply_cqr_intervals(hq05, hq50, hq95, hd["qhat"])
                _append_exp3("few_shot_head", k_val, rep, h_lo, h_med, h_hi, str(hd["guarantee"]).lower(), col_s, hd["adapt_time_s"])

        # Persist calibrators.json (with K=10 rep=0 affine) for live exp4!
        write_json(fold_dir / "calibrators.json", {
            "qhat_src": float(qhat_src),
            "guarantee_src": bool(g_src),
            "affine": saved_aff_k10,
            "direction": direction_label,
        })

    meta = {
        "run_id": run_id, "timestamp_utc": ts, "direction": direction_label,
        "src_hw": src_hw, "tgt_hw": tgt_hw,
        "calib_pool_per_fold": pool_sizes,
        "feasible_ks": feasible_ks,
        "skipped_ks": skipped_ks,
        "skipped_reason": "K=50 exceeds min(calib_pool)=20 on TPC-H SF1 v0..v4",
        "inputs": common_inputs,
    }
    if direction_label == "forward":
        _write_csv(OUT_DIR / "exp1_base_reproduction.csv", EXP1_HDR, exp1_rows, meta)
        _write_csv(OUT_DIR / "exp2_uncertainty_calibration.csv", EXP2_HDR, exp2_rows, meta)
        # Per-template coverage table
        d2 = pd.DataFrame(exp2_rows)
        cov_rows = []
        for (hw, m, sg), g in d2[d2["method"].isin(["ensemble_raw", "ensemble_cqr"])].groupby(["hw_id", "method", "split_group"]):
            cv = g["covered"].astype(bool).to_numpy()
            cov_rows.append({
                "hw_id": hw, "method": m, "split_group": sg,
                "n_plans": int(len(g)), "n_covered": int(cv.sum()),
                "coverage": round(float(cv.mean()), 4),
                "mean_log_width": round(float(g["log_width"].astype(float).mean()), 4),
                "med_qerror": round(float(g["q_error"].astype(float).median()), 4),
            })
        pd.DataFrame(cov_rows).sort_values(["hw_id", "method", "split_group"]).to_csv(OUT_DIR / "exp2_coverage_per_template.csv", index=False)

    exp3_csv = OUT_DIR / f"{out_prefix}.csv"
    sum_csv = OUT_DIR / f"{out_prefix}_summary_mean_sd.csv"
    _write_csv(exp3_csv, EXP3_HDR, exp3_rows, meta)
    _summarize_exp3(exp3_rows, sum_csv)

    print(f"\n=== [{direction_label}] Summary (mean ± SD across 5 reps) ===")
    print(pd.read_csv(sum_csv).to_string(index=False))
    return 0


def _run_exp5() -> int:
    exp_cfg = config.load("configs/experiments.yaml")
    seed = int(exp_cfg["seed"])
    n_boot = int(exp_cfg["bootstrap_samples"])
    ts = utc_now_iso()
    sha = git_sha()
    run_id = f"stage3-exp5-{ts.replace(':', '').replace('-', '')}"

    d2 = pd.read_csv(OUT_DIR / "exp2_uncertainty_calibration.csv")
    d3 = pd.read_csv(OUT_DIR / "exp3_few_shot_adaptation.csv")
    rev_path = OUT_DIR / "exp3_reverse_adaptation.csv"
    d4_path = OUT_DIR / "exp4_end_to_end_latency.csv"
    rows: list[dict[str, object]] = []

    def _add_test(comp, ma, mb, ra, rb, ka, kb, hw, metric, ga, gb, run_mode="docker"):
        common = sorted(set(ga.index) & set(gb.index))
        if not common:
            return
        res = paired_wilcoxon_test(ga.loc[common].to_numpy(float), gb.loc[common].to_numpy(float), n_boot=n_boot, seed=seed)
        rows.append({
            "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": seed,
            "fold": -1, "run_mode": run_mode, "row_type": "test", "comparison": comp,
            "method_a": ma, "method_b": mb, "rule_a": ra, "rule_b": rb,
            "K_a": ka, "K_b": kb, "dataset": "tpch", "hw_id": hw, "metric": metric,
            "value_a": res["value_a"], "value_b": res["value_b"], "diff": res["diff"],
            "ci_low": res["ci_low"], "ci_high": res["ci_high"], "n_pairs": int(res["n_pairs"]),
            "test_name": res["test_name"], "statistic": res["statistic"],
            "p_value": res["p_value"], "p_holm": res["p_value"], "effect_size": res["effect_size"],
        })

    # Exp2 tests on source & target
    for hw in ("source", "target"):
        sub = d2[d2["hw_id"] == hw]
        if sub.empty:
            continue
        ga = sub[sub["method"] == "ensemble_cqr"].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        gb = sub[sub["method"] == "li2024"].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        _add_test("ensemble_cqr_vs_li2024", "ensemble_cqr", "li2024", "", "", 0, 0, hw, "ln_q_error", ga, gb)

        # Coverage template-bootstrap ablation: CQR vs raw
        ca = sub[sub["method"] == "ensemble_cqr"].groupby("split_group")["covered"].apply(lambda s: float(s.astype(bool).mean()))
        cb = sub[sub["method"] == "ensemble_raw"].groupby("split_group")["covered"].apply(lambda s: float(s.astype(bool).mean()))
        common = sorted(set(ca.index) & set(cb.index))
        if common:
            diffs = ca.loc[common].to_numpy(float) - cb.loc[common].to_numpy(float)
            lo, hi = paired_bootstrap_ci(diffs, stat_fn=np.mean, n_boot=n_boot, seed=seed)
            rows.append({
                "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": seed,
                "fold": -1, "run_mode": "docker", "row_type": "ablation", "comparison": "cqr_vs_raw_coverage",
                "method_a": "ensemble_cqr", "method_b": "ensemble_raw", "rule_a": "", "rule_b": "",
                "K_a": 0, "K_b": 0, "dataset": "tpch", "hw_id": hw, "metric": "coverage",
                "value_a": float(ca.loc[common].mean()), "value_b": float(cb.loc[common].mean()),
                "diff": float(diffs.mean()), "ci_low": lo, "ci_high": hi, "n_pairs": len(common),
                "test_name": "template_bootstrap_ci", "statistic": "", "p_value": "", "p_holm": "", "effect_size": "",
            })

    # Exp3 forward tests
    for comp, ma, ka, mb, kb in (
        ("few_shot_affine_k10_vs_zero_shot", "few_shot_affine", 10, "zero_shot", 0),
        ("few_shot_affine_k20_vs_zero_shot", "few_shot_affine", 20, "zero_shot", 0),
        ("few_shot_affine_k10_vs_target_only", "few_shot_affine", 10, "target_only", -1),
        ("few_shot_head_k10_vs_zero_shot", "few_shot_head", 10, "zero_shot", 0),
    ):
        ga = d3[(d3["method"] == ma) & (d3["K"] == ka)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        gb = d3[(d3["method"] == mb) & (d3["K"] == kb)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        _add_test(comp, ma, mb, "", "", ka, kb, "target", "ln_q_error", ga, gb)

    # Reverse test (T1_slow -> S1_dev)
    if rev_path.exists():
        dr = pd.read_csv(rev_path)
        ga = dr[(dr["method"] == "few_shot_affine") & (dr["K"] == 10)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        gb = dr[(dr["method"] == "zero_shot") & (dr["K"] == 0)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        _add_test("reverse_affine_k10_vs_zero_shot", "few_shot_affine", "zero_shot", "", "", 10, 0, "source_reverse", "ln_q_error", ga, gb)

    # Live Exp4 tests if present
    if d4_path.exists():
        d4 = pd.read_csv(d4_path)
        for hw in sorted(d4["hw_id"].unique()):
            sub = d4[d4["hw_id"] == hw]
            for comp, ma, ra, ka, mb, rb, kb in (
                ("upper_vs_catalyst_aqe", "ensemble_cqr", "upper", 0, "catalyst_aqe", "default", 0),
                ("affine_upper_k10_vs_catalyst_aqe", "few_shot_affine", "upper", 10, "catalyst_aqe", "default", 0),
                ("affine_upper_k10_vs_median_k10", "few_shot_affine", "upper", 10, "few_shot_affine", "median", 10),
                ("affine_upper_k10_vs_li2024", "few_shot_affine", "upper", 10, "li2024", "median", 0),
                ("ensemble_cqr_upper_vs_li2024", "ensemble_cqr", "upper", 0, "li2024", "median", 0),
            ):
                ga = sub[(sub["method"] == ma) & (sub["rule"] == ra) & (sub["K"] == ka)].groupby("split_group")["total_s"].median()
                gb = sub[(sub["method"] == mb) & (sub["rule"] == rb) & (sub["K"] == kb)].groupby("split_group")["total_s"].median()
                _add_test(comp, ma, mb, ra, rb, ka, kb, hw, "total_s", ga, gb)

    # Holm correction per (hw_id, metric) family
    fams: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(rows):
        if r["row_type"] == "test":
            fams.setdefault((str(r["hw_id"]), str(r["metric"])), []).append(i)
    for idxs in fams.values():
        pvals = [float(rows[i]["p_value"]) for i in idxs]
        adj = holm_correct(pvals)
        for i, pa in zip(idxs, adj):
            rows[i]["p_holm"] = float(pa)

    _write_csv(OUT_DIR / "exp5_ablation_and_significance.csv", EXP5_HDR, rows, {
        "run_id": run_id, "timestamp_utc": ts, "n_rows": len(rows),
        "included_exp4": d4_path.exists(), "included_reverse": rev_path.exists(),
    })
    print(f"\n=== Exp5 ({len(rows)} rows) ===")
    print(pd.DataFrame(rows)[["row_type", "hw_id", "metric", "comparison", "value_a", "value_b", "diff", "p_value", "p_holm", "effect_size"]].to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["forward", "reverse", "exp5", "all"], default="all")
    args = parser.parse_args()
    if args.phase in ("forward", "all"):
        _run_adaptation_direction(
            src_hw="source", tgt_hw="target",
            models_dir=Path("data/models_v2"), reuse_source_models=True,
            direction_label="forward", out_prefix="exp3_few_shot_adaptation",
        )
    if args.phase in ("reverse", "all"):
        _run_adaptation_direction(
            src_hw="target", tgt_hw="source",
            models_dir=Path("data/models_v2_reverse"), reuse_source_models=False,
            direction_label="reverse", out_prefix="exp3_reverse_adaptation",
        )
    if args.phase in ("exp5", "all"):
        _run_exp5()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
