"""BD-04 v3 Follow-Up (Priority 1, Items 1-3) — strictly using existing v2 data, zero Spark runs.

Writes ONLY to `results/csv/v3/` (keeps v1 `results/csv/` and v2 `results/csv/v2/` completely untouched).
All new settings chosen strictly on train/validation folds only per `docs/v3_plan.md` (committed at 0e67418).

Items:
  1. Fair `target_only_fair`: M=5 quantile ensemble trained on ALL target train templates (+ target val for early stopping/CQR).
  2. Patel-style adapter (`arXiv:2611.05892`): `affine+parallel` (shuffle-join pi(x)) + per-template offsets + OUR LOQO conformal wrapper,
     evaluated in BOTH:
       (a) Seen-template protocol (5-fold leave-one-variant-out, round-robin K=5,10,22,44 x 5 reps)
       (b) Unseen-template protocol (`splits_sf1.csv`, template-grouped 5-fold, K=5,10,20 x 5 reps)
  3. Offline planning-overhead gating simulation (val-chosen threshold tau per fold; STRICTLY labeled OFFLINE SIMULATION).
"""
from __future__ import annotations

import copy
import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from bd04.base_model.data_stats import extract_table_raw_features, load_data_ae, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import git_sha, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.few_shot_adapter.adapter import (
    adapt_few_shot_affine,
    adapt_few_shot_head,
    apply_affine_transform,
    assert_calib_only,
)
from bd04.metrics.coverage import empirical_coverage, is_covered, log_width
from bd04.metrics.qerror import q_error, summarize_predictions
from bd04.metrics.stats_tests import holm_correct, paired_wilcoxon_test
from bd04.plan_extractor.labels import aggregate_plan_labels
from bd04.uncertainty_model.conformal import apply_cqr_intervals, compute_nonconformity_scores, fit_cqr_offset
from bd04.uncertainty_model.train import build_quantile_model, predict_ensemble, train_quantile_member

OUT_DIR = Path("results/csv/v3")
PLANS_PATH = Path("data/processed/plans_v2.jsonl")
RUNS_PATH = Path("data/processed/runs_v2.parquet")
SPLITS_PATH = Path("data/processed/splits_sf1.csv")
MODELS_V2 = Path("data/models_v2")
V2_EXP2 = Path("results/csv/v2/exp2_uncertainty_calibration.csv")
V2_EXP3 = Path("results/csv/v2/exp3_few_shot_adaptation.csv")
V2_EXP4 = Path("results/csv/v2/exp4_end_to_end_latency.csv")

LAMBDA_GRID = np.logspace(-6, 5, 45)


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


def _is_shuffle_parallel(plan: dict) -> float:
    """Spark analogue of Patel (2026) parallel indicator pi(x): 1.0 iff plan has SortMergeJoin or ShuffledHashJoin."""
    for n in plan.get("nodes", []):
        op = str(n.get("op", ""))
        if "SortMergeJoin" in op or "ShuffledHashJoin" in op:
            return 1.0
    return 0.0


def _fit_ridge_loo(X: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Unpenalized intercept + L2-penalized slopes, lambda selected by weighted LOO over 45 values in [1e-6, 1e5]."""
    n = len(y)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12) * n
    if X.shape[1] == 0 or n <= 2:
        return float(np.sum(w * y) / np.maximum(w.sum(), 1e-12)), np.zeros(X.shape[1], dtype=np.float64)

    # Center y and X weighted
    y_bar = float(np.sum(w * y) / w.sum())
    x_bar = np.sum(w[:, None] * X, axis=0) / w.sum()
    Xc = X - x_bar[None, :]
    yc = y - y_bar
    sw = np.sqrt(w)
    Xw = Xc * sw[:, None]
    yw = yc * sw

    d = Xw.shape[1]
    XtX = Xw.T @ Xw
    Xty = Xw.T @ yw
    best_mse = float("inf")
    best_beta = np.zeros(d, dtype=np.float64)

    for lam in LAMBDA_GRID:
        A = XtX + lam * np.eye(d, dtype=np.float64)
        try:
            beta = np.linalg.solve(A, Xty)
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            continue
        resid = yw - Xw @ beta
        # Diagonal of weighted hat matrix (plus intercept leverage 1/n)
        h_diag = np.clip(np.sum((Xw @ Ainv) * Xw, axis=1) + (w / n), 0.0, 0.999)
        loo_mse = float(np.mean((resid / (1.0 - h_diag)) ** 2))
        if loo_mse < best_mse:
            best_mse = loo_mse
            best_beta = beta

    intercept = y_bar - float(x_bar @ best_beta)
    return float(intercept), best_beta


def _build_patel_design(f_src: np.ndarray, pi: np.ndarray, *, has_both: bool, has_two_each: bool) -> np.ndarray:
    cols = [f_src]
    if has_both:
        cols.append(pi)
    if has_two_each:
        cols.append(pi * f_src)
    return np.column_stack(cols)


def fit_patel_adapter(
    q50_src: np.ndarray,
    pi: np.ndarray,
    y_log: np.ndarray,
    query_uids: list[str],
    templates: list[str],
    *,
    use_template_offsets: bool = True,
) -> dict[str, Any]:
    """Fit Patel (2026) affine+parallel residual model + optional per-template mean residual offsets."""
    e = np.asarray(y_log, dtype=np.float64) - np.asarray(q50_src, dtype=np.float64)
    f = np.asarray(q50_src, dtype=np.float64)
    p = np.asarray(pi, dtype=np.float64)
    # Query weights so each query counts equally regardless of candidate plan count
    counts: dict[str, int] = {}
    for q in query_uids:
        counts[q] = counts.get(q, 0) + 1
    w = np.array([1.0 / counts[q] for q in query_uids], dtype=np.float64)

    # Check plan-class counts at query level (per Patel 2026 rules)
    q_to_has_par: dict[str, int] = {}
    for q, pv in zip(query_uids, p):
        q_to_has_par[q] = max(q_to_has_par.get(q, 0), int(pv > 0.5))
    n1 = sum(q_to_has_par.values())
    n0 = len(q_to_has_par) - n1
    has_both = (n0 >= 1) and (n1 >= 1)
    has_two_each = (n0 >= 2) and (n1 >= 2)

    X = _build_patel_design(f, p, has_both=has_both, has_two_each=has_two_each)
    a, beta = _fit_ridge_loo(X, e, weights=w)
    base_corr = a + X @ beta

    offsets: dict[str, float] = {}
    if use_template_offsets:
        res = e - base_corr
        t_arr = np.asarray(templates, dtype=object)
        for t in sorted(set(templates)):
            m = t_arr == t
            offsets[t] = float(np.sum(w[m] * res[m]) / np.maximum(w[m].sum(), 1e-12))

    return {
        "a": a, "beta": beta, "has_both": has_both, "has_two_each": has_two_each,
        "offsets": offsets, "use_template_offsets": use_template_offsets,
    }


def predict_patel_shift(
    model: dict[str, Any],
    q50_src: np.ndarray,
    pi: np.ndarray,
    templates: list[str],
) -> np.ndarray:
    X = _build_patel_design(np.asarray(q50_src, dtype=np.float64), np.asarray(pi, dtype=np.float64),
                            has_both=model["has_both"], has_two_each=model["has_two_each"])
    c = model["a"] + X @ model["beta"]
    if model["use_template_offsets"]:
        c = c + np.array([model["offsets"].get(t, 0.0) for t in templates], dtype=np.float64)
    return c


def adapt_patel_with_cqr(
    q05_src: np.ndarray,
    q50_src: np.ndarray,
    q95_src: np.ndarray,
    pi: np.ndarray,
    y_log: np.ndarray,
    query_uids: list[str],
    templates: list[str],
    qhat_source: float,
    *,
    use_template_offsets: bool = True,
    coverage: float = 0.90,
) -> dict[str, Any]:
    """Fit Patel (2026) adapter + OUR ADDITION: LOQO conformal recalibration."""
    t0 = time.perf_counter()
    pm = fit_patel_adapter(q50_src, pi, y_log, query_uids, templates, use_template_offsets=use_template_offsets)
    uniq_q = sorted(set(query_uids))
    q_arr = np.asarray(query_uids)
    t_arr = np.asarray(templates, dtype=object)

    loqo_scores: list[float] = []
    for hq in uniq_q:
        hm = q_arr == hq
        fm = ~hm
        if not np.any(fm):
            c_h = np.zeros(int(hm.sum()), dtype=np.float64)
        else:
            pm_k = fit_patel_adapter(
                q50_src[fm], pi[fm], y_log[fm],
                q_arr[fm].tolist(), t_arr[fm].tolist(),
                use_template_offsets=use_template_offsets,
            )
            c_h = predict_patel_shift(pm_k, q50_src[hm], pi[hm], t_arr[hm].tolist())
        # Shift interval symmetrically around adapted median (preserving source spread)
        q05_h = q05_src[hm] + c_h
        q95_h = q95_src[hm] + c_h
        loqo_scores.append(float(np.max(compute_nonconformity_scores(y_log[hm], q05_h, q95_h))))

    k = len(loqo_scores)
    rank = math.ceil(coverage * (k + 1))
    s_sorted = np.sort(np.asarray(loqo_scores, dtype=np.float64))
    if rank > k:
        qhat_t, guar = float(max(qhat_source, float(s_sorted[-1]))), False
    else:
        qhat_t, guar = float(s_sorted[rank - 1]), True

    return {"model": pm, "qhat": qhat_t, "guarantee": guar, "adapt_time_s": time.perf_counter() - t0}


def _patel_geo_mean_qerror(df: pd.DataFrame) -> float:
    """Patel (2026) headline metric: geometric mean over templates of each template's median Q-error."""
    meds = df.groupby("split_group")["q_error"].median().to_numpy(dtype=np.float64)
    meds = meds[meds > 0]
    return float(np.exp(np.mean(np.log(meds)))) if len(meds) else float("nan")


def _round_robin_select(df_pool: pd.DataFrame, k: int, seed: int) -> set[str]:
    """Patel (2026) round-robin: one query per template in shuffled order, then repeat."""
    rng = np.random.default_rng(seed)
    by_t: dict[str, list[str]] = {}
    for t, g in df_pool.groupby("split_group"):
        qs = sorted(g["query_uid"].unique().tolist())
        rng.shuffle(qs)
        by_t[str(t)] = qs
    t_order = sorted(by_t.keys())
    rng.shuffle(t_order)
    chosen: list[str] = []
    idx = 0
    while len(chosen) < k:
        added = False
        for t in t_order:
            if idx < len(by_t[t]):
                chosen.append(by_t[t][idx])
                added = True
                if len(chosen) >= k:
                    break
        if not added:
            break
        idx += 1
    return set(chosen)


def _summarize_protocol(df: pd.DataFrame) -> pd.DataFrame:
    rep_rows = []
    for (m, k, rep), g in df.groupby(["method", "K", "rep"]):
        s = summarize_predictions(g["median_s"].astype(float), g["actual_s"].astype(float))
        cov = empirical_coverage(g["lower_s"].astype(float), g["upper_s"].astype(float), g["actual_s"].astype(float))
        mlw = float(np.mean(np.log(np.maximum(g["upper_s"].astype(float), 1e-12) / np.maximum(g["lower_s"].astype(float), 1e-12))))
        rep_rows.append({
            "method": m, "K": int(k), "rep": int(rep),
            "gm_tmpl_qe": _patel_geo_mean_qerror(g),
            "med_qerror": s["median_qerror"],
            "p90_qerror": s["p90_qerror"],
            "raw_r2": s["r2"], "raw_cor": s["pearson_cor"],
            "coverage": cov, "mean_log_width": mlw,
            "guarantee_frac": float(np.mean([str(x).lower() == "true" for x in g["guarantee"]])),
            "mean_adapt_s": float(g["adapt_time_s"].astype(float).mean()),
        })
    rdf = pd.DataFrame(rep_rows)
    out = []
    for (m, k), g in rdf.groupby(["method", "K"]):
        def _msd(c: str) -> tuple[float, float]:
            v = g[c].to_numpy(float)
            return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        out.append({
            "method": m, "K": int(k), "n_reps": len(g),
            "gm_tmpl_qe_mean": round(_msd("gm_tmpl_qe")[0], 4), "gm_tmpl_qe_sd": round(_msd("gm_tmpl_qe")[1], 4),
            "med_qerror_mean": round(_msd("med_qerror")[0], 4), "med_qerror_sd": round(_msd("med_qerror")[1], 4),
            "p90_qerror_mean": round(_msd("p90_qerror")[0], 4),
            "raw_r2_mean": round(_msd("raw_r2")[0], 4), "raw_cor_mean": round(_msd("raw_cor")[0], 4),
            "coverage_mean": round(_msd("coverage")[0], 4), "coverage_sd": round(_msd("coverage")[1], 4),
            "mean_log_width_mean": round(_msd("mean_log_width")[0], 4),
            "guarantee_frac": round(float(g["guarantee_frac"].mean()), 4),
            "mean_adapt_s": round(float(g["mean_adapt_s"].mean()), 4),
        })
    return pd.DataFrame(out).sort_values(["K", "method"])


def run_items_1_and_2() -> None:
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
    tbl_raw = extract_table_raw_features(Path("data/parquet"), "tpch", 1)

    # ---------- PART A: UNSEEN-TEMPLATE PROTOCOL (Item 1 fair target_only + Item 2 Patel fallback) ----------
    print("\n================ [v3 Item 1 + 2a] UNSEEN-TEMPLATE PROTOCOL ================")
    unseen_rows: list[dict[str, object]] = []
    fair_to_rows: list[dict[str, object]] = []

    for fold in range(5):
        print(f"--- Unseen Fold {fold}/4 ---")
        f_sp = splits[splits["fold"] == fold]
        train_q = set(f_sp[f_sp["role"] == "train"]["query_uid"])
        val_q = set(f_sp[f_sp["role"] == "val"]["query_uid"])
        test_q = set(f_sp[f_sp["role"] == "test"]["query_uid"])

        # Load saved v2 source ensemble + w2v + ae
        fold_dir = MODELS_V2 / f"fold{fold}"
        base_dir = fold_dir / "li2024" / f"seed{base_seed}"
        w2v = Word2Vec.load(str(base_dir / "w2v.model"))
        _, tbl_emb = load_data_ae(base_dir / "data_ae.pt", dims=ae_cfg["dims"])
        members = []
        for m_idx in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            m.load_state_dict(torch.load(fold_dir / "ensemble" / f"seed{base_seed + m_idx}" / "model.pt", map_location="cpu", weights_only=False))
            m.eval()
            members.append(m)

        def _batch(ps: list[dict]) -> dict[str, torch.Tensor]:
            return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for p in ps])

        va_src_p, va_src_l = _gather(labels, plan_index, val_q, "source", mode="calib")
        vq05, _, vq95, _ = predict_ensemble(members, _batch(va_src_p))
        qhat_src, g_src = fit_cqr_offset(np.log(np.maximum([float(r["actual_s"]) for r in va_src_l], 0.001)), vq05, vq95, coverage=target_cov)

        te_tgt_p, te_tgt_l = _gather(labels, plan_index, test_q, "target", mode="eval")
        te_tgt_b = _batch(te_tgt_p)
        te_tgt_y = np.array([float(r["actual_s"]) for r in te_tgt_l], dtype=np.float64)
        te_pi = np.array([_is_shuffle_parallel(p) for p in te_tgt_p], dtype=np.float64)
        te_tmpls = [f"tpch:{p['template_id']}" for p in te_tgt_p]
        te_q05, te_q50, te_q95, _ = predict_ensemble(members, te_tgt_b)

        def _add(target_list, method, k_val, rep, lo_s, med_s, hi_s, guar, ad_s):
            qe = q_error(med_s, te_tgt_y)
            cv = is_covered(lo_s, hi_s, te_tgt_y)
            for pr, lr, lo, med, hi, qv, ci in zip(te_tgt_p, te_tgt_l, lo_s, med_s, hi_s, qe, cv):
                target_list.append({
                    "fold": fold, "method": method, "K": k_val, "rep": rep,
                    "split_group": f"tpch:{pr['template_id']}", "query_uid": pr["query_uid"],
                    "plan_id": pr["plan_id"], "actual_s": float(lr["actual_s"]),
                    "lower_s": float(lo), "median_s": float(med), "upper_s": float(hi),
                    "q_error": float(qv), "covered": bool(ci), "guarantee": bool(guar),
                    "adapt_time_s": float(ad_s), "status": lr["status"],
                })

        # Item 1: FAIR target_only (trained on ALL target train templates + target val!)
        tr_tgt_p, tr_tgt_l = _gather(labels, plan_index, train_q, "target", mode="train")
        va_tgt_p, va_tgt_l = _gather(labels, plan_index, val_q, "target", mode="calib")
        t_to0 = time.perf_counter()
        w2v_t = train_word2vec(tr_tgt_p, dim=w2v_dim, window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
        _, tbl_emb_t = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)
        def _batch_t(ps: list[dict]) -> dict[str, torch.Tensor]:
            return collate_plans([encode_plan(p, w2v_t, tbl_emb_t, feat_cfg, w2v_dim=w2v_dim) for p in ps])
        tr_tb, va_tb, te_tb = _batch_t(tr_tgt_p), _batch_t(va_tgt_p), _batch_t(te_tgt_p)
        tr_ty = np.array([float(r["actual_s"]) for r in tr_tgt_l], dtype=np.float32)
        va_ty = np.array([float(r["actual_s"]) for r in va_tgt_l], dtype=np.float32)
        tr_tc = np.array([bool(r["is_censored"]) for r in tr_tgt_l], dtype=bool)
        va_tc = np.array([bool(r["is_censored"]) for r in va_tgt_l], dtype=bool)
        to_members = []
        for m_idx in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            train_quantile_member(m, tr_tb, tr_ty, va_tb, va_ty, model_cfg=model_cfg, seed=base_seed + m_idx, max_epochs_override=max_epochs, train_is_censored=tr_tc, val_is_censored=va_tc)
            to_members.append(m)
        tv_q05, _, tv_q95, _ = predict_ensemble(to_members, va_tb)
        to_qh, to_g = fit_cqr_offset(np.log(np.maximum(va_ty, 0.001)), tv_q05, tv_q95, coverage=target_cov)
        tt_q05, tt_q50, tt_q95, _ = predict_ensemble(to_members, te_tb)
        to_lo, to_med, to_hi = apply_cqr_intervals(tt_q05, tt_q50, tt_q95, to_qh)
        to_s = time.perf_counter() - t_to0
        _add(fair_to_rows, "target_only_fair", -1, 0, to_lo, to_med, to_hi, to_g, to_s)
        _add(unseen_rows, "target_only_fair", -1, 0, to_lo, to_med, to_hi, to_g, to_s)

        # Patel affine+parallel (unseen templates -> fallback = affine+parallel without offset)
        for k_val in (5, 10, 20):
            for rep in range(5):
                cp_df = f_sp[(f_sp["role"] == "calib_pool") & (f_sp["calib_rep"] == rep)].sort_values("calib_rank")
                chosen_q = set(cp_df.head(k_val)["query_uid"])
                allowed_q = set(cp_df["query_uid"])
                cp_p, cp_l = _gather(labels, plan_index, chosen_q, "target", mode="calib")
                c_uids = [p["query_uid"] for p in cp_p]
                assert_calib_only(c_uids, allowed_q)
                c_tmpls = [f"tpch:{p['template_id']}" for p in cp_p]
                c_pi = np.array([_is_shuffle_parallel(p) for p in cp_p], dtype=np.float64)
                c_y_log = np.log(np.maximum(np.array([float(r["actual_s"]) for r in cp_l], dtype=np.float64), 0.001))
                cq05, cq50, cq95, _ = predict_ensemble(members, _batch(cp_p))

                pat = adapt_patel_with_cqr(cq05, cq50, cq95, c_pi, c_y_log, c_uids, c_tmpls, qhat_src, use_template_offsets=True, coverage=target_cov)
                sh = predict_patel_shift(pat["model"], te_q50, te_pi, te_tmpls)
                p_lo, p_med, p_hi = apply_cqr_intervals(te_q05 + sh, te_q50 + sh, te_q95 + sh, pat["qhat"])
                _add(unseen_rows, "patel_template_corr", k_val, rep, p_lo, p_med, p_hi, pat["guarantee"], pat["adapt_time_s"])

    # Merge with v2 exp3 rows (zero_shot, target_only_calib, few_shot_affine, few_shot_head) for apples-to-apples comparison!
    v2_e3 = pd.read_csv(V2_EXP3)
    v2_e3["method"] = v2_e3["method"].replace({"target_only": "target_only_calib"})
    cols = ["fold", "method", "K", "rep", "split_group", "query_uid", "plan_id", "actual_s", "lower_s", "median_s", "upper_s", "q_error", "covered", "guarantee", "adapt_time_s", "status"]
    unseen_df = pd.concat([v2_e3[cols], pd.DataFrame(unseen_rows)[cols]], ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fair_to_rows).to_csv(OUT_DIR / "exp3_fair_target_only.csv", index=False)
    unseen_df.to_csv(OUT_DIR / "patel_unseen_template.csv", index=False)
    unseen_sum = _summarize_protocol(unseen_df)
    unseen_sum.to_csv(OUT_DIR / "patel_unseen_summary.csv", index=False)
    print("\n=== Unseen-Template Summary (includes fair target_only & Patel fallback) ===")
    print(unseen_sum.to_string(index=False))

    # Wilcoxon / Holm tests involving target_only_fair
    exp5_rows = []
    for comp, ma, ka, mb, kb in (
        ("target_only_fair_vs_target_only_calib", "target_only_fair", -1, "target_only_calib", -1),
        ("few_shot_affine_k10_vs_target_only_fair", "few_shot_affine", 10, "target_only_fair", -1),
        ("few_shot_head_k10_vs_target_only_fair", "few_shot_head", 10, "target_only_fair", -1),
        ("zero_shot_vs_target_only_fair", "zero_shot", 0, "target_only_fair", -1),
        ("patel_k10_vs_few_shot_affine_k10", "patel_template_corr", 10, "few_shot_affine", 10),
        ("patel_k10_vs_zero_shot", "patel_template_corr", 10, "zero_shot", 0),
    ):
        ga = unseen_df[(unseen_df["method"] == ma) & (unseen_df["K"] == ka)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        gb = unseen_df[(unseen_df["method"] == mb) & (unseen_df["K"] == kb)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        common = sorted(set(ga.index) & set(gb.index))
        res = paired_wilcoxon_test(ga.loc[common].to_numpy(float), gb.loc[common].to_numpy(float), n_boot=10_000, seed=base_seed)
        exp5_rows.append({"protocol": "unseen", "comparison": comp, **res})
    adj = holm_correct([r["p_value"] for r in exp5_rows])
    for r, pa in zip(exp5_rows, adj):
        r["p_holm"] = float(pa)
    pd.DataFrame(exp5_rows).to_csv(OUT_DIR / "exp5_v3_comparisons.csv", index=False)
    print("\n=== v3 Unseen Wilcoxon / Holm Tests ===")
    print(pd.DataFrame(exp5_rows)[["comparison", "value_a", "value_b", "diff", "p_value", "p_holm", "effect_size"]].to_string(index=False))

    # ---------- PART B: SEPARATE SEEN-TEMPLATE PROTOCOL (5-fold leave-one-variant-out) ----------
    print("\n================ [v3 Item 2b] SEEN-TEMPLATE PROTOCOL (leave-one-variant-out) ================")
    seen_rows: list[dict[str, object]] = []
    all_q = sorted(runs["query_uid"].unique())
    q_to_v = {q: int(q.rsplit("-v", 1)[1]) for q in all_q}

    for v_test in range(5):
        v_val = (v_test + 1) % 5
        tr_q = {q for q in all_q if q_to_v[q] not in (v_test, v_val)}
        va_q = {q for q in all_q if q_to_v[q] == v_val}
        te_q = {q for q in all_q if q_to_v[q] == v_test}
        print(f"--- Seen Fold v_test={v_test} (val=v{v_val}, tr={len(tr_q)}q, te={len(te_q)}q) ---")

        tr_sp, tr_sl = _gather(labels, plan_index, tr_q, "source", mode="train")
        va_sp, va_sl = _gather(labels, plan_index, va_q, "source", mode="calib")
        te_tp, te_tl = _gather(labels, plan_index, te_q, "target", mode="eval")
        tr_tp, tr_tl = _gather(labels, plan_index, tr_q, "target", mode="train")
        va_tp, va_tl = _gather(labels, plan_index, va_q, "target", mode="calib")

        w2v_s = train_word2vec(tr_sp, dim=w2v_dim, window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
        _, tbl_emb_s = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)
        def _bs(ps): return collate_plans([encode_plan(p, w2v_s, tbl_emb_s, feat_cfg, w2v_dim=w2v_dim) for p in ps])

        tr_sb, va_sb, te_tb = _bs(tr_sp), _bs(va_sp), _bs(te_tp)
        tr_sy = np.array([float(r["actual_s"]) for r in tr_sl], dtype=np.float32)
        va_sy = np.array([float(r["actual_s"]) for r in va_sl], dtype=np.float32)
        tr_sc = np.array([bool(r["is_censored"]) for r in tr_sl], dtype=bool)
        va_sc = np.array([bool(r["is_censored"]) for r in va_sl], dtype=bool)

        src_ens = []
        for m_idx in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            train_quantile_member(m, tr_sb, tr_sy, va_sb, va_sy, model_cfg=model_cfg, seed=base_seed + m_idx, max_epochs_override=max_epochs, train_is_censored=tr_sc, val_is_censored=va_sc)
            src_ens.append(m)

        vq05, _, vq95, _ = predict_ensemble(src_ens, va_sb)
        qhat_s, g_s = fit_cqr_offset(np.log(np.maximum(va_sy, 0.001)), vq05, vq95, coverage=target_cov)
        te_q05, te_q50, te_q95, _ = predict_ensemble(src_ens, te_tb)
        te_ty = np.array([float(r["actual_s"]) for r in te_tl], dtype=np.float64)
        te_pi = np.array([_is_shuffle_parallel(p) for p in te_tp], dtype=np.float64)
        te_tmpls = [f"tpch:{p['template_id']}" for p in te_tp]

        def _add_s(method, k_val, rep, lo_s, med_s, hi_s, guar, ad_s):
            qe = q_error(med_s, te_ty)
            cv = is_covered(lo_s, hi_s, te_ty)
            for pr, lr, lo, med, hi, qv, ci in zip(te_tp, te_tl, lo_s, med_s, hi_s, qe, cv):
                seen_rows.append({
                    "fold": v_test, "method": method, "K": k_val, "rep": rep,
                    "split_group": f"tpch:{pr['template_id']}", "query_uid": pr["query_uid"],
                    "plan_id": pr["plan_id"], "actual_s": float(lr["actual_s"]),
                    "lower_s": float(lo), "median_s": float(med), "upper_s": float(hi),
                    "q_error": float(qv), "covered": bool(ci), "guarantee": bool(guar),
                    "adapt_time_s": float(ad_s), "status": lr["status"],
                })

        # zero_shot
        _add_s("zero_shot", 0, 0, *apply_cqr_intervals(te_q05, te_q50, te_q95, qhat_s), g_s, 0.0)

        # target_only_seen (all 3 target train variants + target val variant!)
        t_to0 = time.perf_counter()
        tr_t_b, va_t_b = _bs(tr_tp), _bs(va_tp)
        tr_t_y = np.array([float(r["actual_s"]) for r in tr_tl], dtype=np.float32)
        va_t_y = np.array([float(r["actual_s"]) for r in va_tl], dtype=np.float32)
        to_s_ens = []
        for m_idx in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            train_quantile_member(m, tr_t_b, tr_t_y, va_t_b, va_t_y, model_cfg=model_cfg, seed=base_seed + m_idx, max_epochs_override=max_epochs)
            to_s_ens.append(m)
        sv05, _, sv95, _ = predict_ensemble(to_s_ens, va_t_b)
        sqh, sg = fit_cqr_offset(np.log(np.maximum(va_t_y, 0.001)), sv05, sv95, coverage=target_cov)
        st05, st50, st95, _ = predict_ensemble(to_s_ens, te_tb)
        _add_s("target_only_seen", -1, 0, *apply_cqr_intervals(st05, st50, st95, sqh), sg, time.perf_counter() - t_to0)

        # Pool DataFrame for Patel round-robin draws strictly from target train variants
        pool_df = pd.DataFrame([{"query_uid": p["query_uid"], "split_group": f"tpch:{p['template_id']}"} for p in tr_tp]).drop_duplicates()

        for k_val in (5, 10, 22, 44):
            for rep in range(5):
                chosen_q = _round_robin_select(pool_df, k_val, seed=base_seed + 100 * v_test + 10 * k_val + rep)
                cp_p, cp_l = _gather(labels, plan_index, chosen_q, "target", mode="calib")
                c_uids = [p["query_uid"] for p in cp_p]
                assert_calib_only(c_uids, tr_q)
                c_tmpls = [f"tpch:{p['template_id']}" for p in cp_p]
                c_pi = np.array([_is_shuffle_parallel(p) for p in cp_p], dtype=np.float64)
                c_y_log = np.log(np.maximum(np.array([float(r["actual_s"]) for r in cp_l], dtype=np.float64), 0.001))
                cp_b = _bs(cp_p)
                cq05, cq50, cq95, _ = predict_ensemble(src_ens, cp_b)

                # 1. Global few_shot_affine
                aff = adapt_few_shot_affine(cq05, cq50, cq95, c_y_log, c_uids, qhat_s, lambda_a=float(aff_cfg["lambda_a"]), lambda_b=float(aff_cfg["lambda_b"]), coverage=target_cov)
                aq05, aq50, aq95 = apply_affine_transform(te_q05, te_q50, te_q95, aff["a"], aff["b"])
                _add_s("few_shot_affine", k_val, rep, *apply_cqr_intervals(aq05, aq50, aq95, aff["qhat"]), aff["guarantee"], aff["adapt_time_s"])

                # 2. Head fine-tuning (encoder frozen) — reps 0..2 for K=5,10,22 and rep 0 for K=44 to fit 2h budget
                if (k_val <= 22 and rep < 3) or (k_val == 44 and rep == 0):
                    hd = adapt_few_shot_head(src_ens, cp_b, c_y_log, c_uids, qhat_s, lr=float(hd_cfg["lr"]), steps=int(hd_cfg["steps"]), l2sp=float(hd_cfg["l2sp"]), quantiles=quantiles, coverage=target_cov)
                    ad_m = []
                    for ms, hsd in zip(src_ens, hd["head_states"]):
                        mc = copy.deepcopy(ms)
                        mc.head.load_state_dict(hsd)
                        mc.eval()
                        ad_m.append(mc)
                    hq05, hq50, hq95, _ = predict_ensemble(ad_m, te_tb)
                    _add_s("few_shot_head", k_val, rep, *apply_cqr_intervals(hq05, hq50, hq95, hd["qhat"]), hd["guarantee"], hd["adapt_time_s"])

                # 3. Patel affine+parallel (no template offsets) + OUR CQR wrapper
                pat_ap = adapt_patel_with_cqr(cq05, cq50, cq95, c_pi, c_y_log, c_uids, c_tmpls, qhat_s, use_template_offsets=False, coverage=target_cov)
                shap = predict_patel_shift(pat_ap["model"], te_q50, te_pi, te_tmpls)
                _add_s("patel_affine_parallel", k_val, rep, *apply_cqr_intervals(te_q05 + shap, te_q50 + shap, te_q95 + shap, pat_ap["qhat"]), pat_ap["guarantee"], pat_ap["adapt_time_s"])

                # 4. Patel template correction (affine+parallel + per-template offsets) + OUR CQR wrapper
                pat_tc = adapt_patel_with_cqr(cq05, cq50, cq95, c_pi, c_y_log, c_uids, c_tmpls, qhat_s, use_template_offsets=True, coverage=target_cov)
                shtc = predict_patel_shift(pat_tc["model"], te_q50, te_pi, te_tmpls)
                _add_s("patel_template_corr", k_val, rep, *apply_cqr_intervals(te_q05 + shtc, te_q50 + shtc, te_q95 + shtc, pat_tc["qhat"]), pat_tc["guarantee"], pat_tc["adapt_time_s"])

    seen_df = pd.DataFrame(seen_rows)
    seen_df.to_csv(OUT_DIR / "patel_seen_template.csv", index=False)
    seen_sum = _summarize_protocol(seen_df)
    seen_sum.to_csv(OUT_DIR / "patel_seen_summary.csv", index=False)
    print("\n=== Seen-Template Protocol Summary (5-fold leave-one-variant-out, round-robin) ===")
    print(seen_sum.to_string(index=False))

    # Wilcoxon on seen-template K=22 (1 query per template!)
    seen_tests = []
    for comp, ma, ka, mb, kb in (
        ("seen_patel_k22_vs_few_shot_affine_k22", "patel_template_corr", 22, "few_shot_affine", 22),
        ("seen_patel_k22_vs_few_shot_head_k22", "patel_template_corr", 22, "few_shot_head", 22),
        ("seen_patel_k22_vs_zero_shot", "patel_template_corr", 22, "zero_shot", 0),
        ("seen_patel_k22_vs_target_only_seen", "patel_template_corr", 22, "target_only_seen", -1),
    ):
        ga = seen_df[(seen_df["method"] == ma) & (seen_df["K"] == ka)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        gb = seen_df[(seen_df["method"] == mb) & (seen_df["K"] == kb)].groupby("split_group")["q_error"].apply(lambda s: float(np.median(np.log(s))))
        common = sorted(set(ga.index) & set(gb.index))
        res = paired_wilcoxon_test(ga.loc[common].to_numpy(float), gb.loc[common].to_numpy(float), n_boot=10_000, seed=base_seed)
        seen_tests.append({"protocol": "seen", "comparison": comp, **res})
    adj_s = holm_correct([r["p_value"] for r in seen_tests])
    for r, pa in zip(seen_tests, adj_s):
        r["p_holm"] = float(pa)
    pd.concat([pd.DataFrame(exp5_rows), pd.DataFrame(seen_tests)], ignore_index=True).to_csv(OUT_DIR / "exp5_v3_comparisons.csv", index=False)
    print("\n=== v3 Seen-Template Wilcoxon / Holm Tests ===")
    print(pd.DataFrame(seen_tests)[["comparison", "value_a", "value_b", "diff", "p_value", "p_holm", "effect_size"]].to_string(index=False))


def run_item_3_offline_gate() -> None:
    print("\n================ [v3 Item 3] OFFLINE PLANNING-OVERHEAD GATING SIMULATION ================")
    e4 = pd.read_csv(V2_EXP4)
    e2 = pd.read_csv(V2_EXP2)
    splits = pd.read_csv(SPLITS_PATH)
    tau_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e9]

    # Map (hw_id, query_uid, default_plan_id) -> predicted default latency from li2024 & ensemble_cqr (out-of-fold!)
    pred_map: dict[tuple[str, str, str, str], float] = {}
    for _, r in e2.iterrows():
        pred_map[(str(r["hw_id"]), str(r["method"]), str(r["query_uid"]), str(r["plan_id"]))] = float(r["median_s"])

    detail_rows = []
    sum_rows = []

    for hw in ("target", "source"):
        sub4 = e4[e4["hw_id"] == hw]
        # Per-query summary for catalyst_aqe
        cat = sub4[sub4["method"] == "catalyst_aqe"].groupby("query_uid").agg(
            cat_exec=("latency_s", "median"), cat_tot=("total_s", "median")
        )
        methods = [("li2024", "median", 0, "li2024"), ("ensemble_cqr", "upper", 0, "ensemble_cqr")]
        if hw == "target":
            methods.append(("few_shot_affine", "upper", 10, "ensemble_cqr"))

        for m, rule, k_val, pred_src in methods:
            ms = sub4[(sub4["method"] == m) & (sub4["rule"] == rule) & (sub4["K"] == k_val)]
            per_q = ms.groupby("query_uid").agg(
                fold=("fold", "first"),
                default_pid=("default_plan_id", "first"),
                sel_exec=("latency_s", "median"),
                sel_tot=("total_s", "median"),
                is_reg=("is_regression", "any"),
                is_fail=("status", lambda s: (s != "ok").any()),
            ).join(cat)
            per_q["pred_default_s"] = [pred_map.get((hw, pred_src, q, dp), float("nan")) for q, dp in zip(per_q.index, per_q["default_pid"])]

            # Report ungated baseline first
            sum_rows.append({
                "simulation": "OFFLINE_SIMULATION_NOT_LIVE",
                "hw_id": hw, "method": f"{m}:{rule}:K{k_val}", "gate_inf_ms": 0, "mode": "ungated",
                "exec_sum_s": round(float(per_q["sel_exec"].sum()), 2),
                "total_sum_s": round(float(per_q["sel_tot"].sum()), 2),
                "cat_total_s": round(float(per_q["cat_tot"].sum()), 2),
                "pct_gated": 0.0,
                "p95_total_s": round(float(np.percentile(per_q["sel_tot"], 95)), 2),
                "n_reg": int(per_q["is_reg"].sum()),
                "n_fail": int(per_q["is_fail"].sum()),
                "tau_vals": "none",
            })

            for gate_ms in (5, 20, 50):
                gate_s = gate_ms / 1000.0
                chosen_taus = {}
                sim_exec, sim_tot, sim_reg, sim_fail, sim_gated = [], [], [], [], []
                for q, rw in per_q.iterrows():
                    f = int(rw["fold"])
                    # STRICTLY VAL-ONLY: select tau_f from queries whose role == 'val' in fold f (no test peeking!)
                    if f not in chosen_taus:
                        val_q_set = set(splits[(splits["fold"] == f) & (splits["role"] == "val") & (splits["query_uid"].str.endswith("-v0"))]["query_uid"])
                        vq = per_q[per_q.index.isin(val_q_set)]
                        if vq.empty:
                            chosen_taus[f] = 1e9  # conservative fallback: gate everything to catalyst_aqe
                        else:
                            best_t, best_cost = 1e9, float("inf")
                            for t in tau_grid:
                                cost = float(np.where(vq["pred_default_s"] < t, vq["cat_exec"] + gate_s, vq["sel_tot"] + gate_s).sum())
                                if cost < best_cost:
                                    best_cost, best_t = cost, t
                            chosen_taus[f] = best_t
                    tau = chosen_taus[f]
                    gated = bool(rw["pred_default_s"] < tau)
                    ex = float(rw["cat_exec"]) if gated else float(rw["sel_exec"])
                    tot = (float(rw["cat_exec"]) + gate_s) if gated else (float(rw["sel_tot"]) + gate_s)
                    rg = False if gated else bool(rw["is_reg"])
                    fl = False if gated else bool(rw["is_fail"])
                    sim_exec.append(ex); sim_tot.append(tot); sim_reg.append(rg); sim_fail.append(fl); sim_gated.append(gated)
                    if gate_ms == 20:
                        detail_rows.append({
                            "simulation": "OFFLINE_SIMULATION_NOT_LIVE",
                            "hw_id": hw, "method": f"{m}:{rule}:K{k_val}", "fold": f, "query_uid": q,
                            "pred_default_s": round(float(rw["pred_default_s"]), 3), "tau_val_chosen": tau,
                            "gated_to_default": gated, "exec_s": round(ex, 3), "total_s": round(tot, 3),
                            "cat_exec_s": round(float(rw["cat_exec"]), 3), "is_reg": rg, "is_fail": fl,
                        })
                sum_rows.append({
                    "simulation": "OFFLINE_SIMULATION_NOT_LIVE",
                    "hw_id": hw, "method": f"{m}:{rule}:K{k_val}", "gate_inf_ms": gate_ms, "mode": "val_gated",
                    "exec_sum_s": round(float(np.sum(sim_exec)), 2),
                    "total_sum_s": round(float(np.sum(sim_tot)), 2),
                    "cat_total_s": round(float(per_q["cat_tot"].sum()), 2),
                    "pct_gated": round(float(np.mean(sim_gated) * 100.0), 1),
                    "p95_total_s": round(float(np.percentile(sim_tot, 95)), 2),
                    "n_reg": int(np.sum(sim_reg)),
                    "n_fail": int(np.sum(sim_fail)),
                    "tau_vals": str([chosen_taus.get(f) for f in sorted(chosen_taus)]),
                })

    pd.DataFrame(detail_rows).to_csv(OUT_DIR / "exp4_offline_gate_sim.csv", index=False)
    gdf = pd.DataFrame(sum_rows)
    gdf.to_csv(OUT_DIR / "exp4_offline_gate_summary.csv", index=False)
    write_json(OUT_DIR / "v3_priority1.meta.json", {
        "status": "follow_up_v3",
        "timestamp_utc": utc_now_iso(), "git_sha": git_sha(),
        "plan_doc": "docs/v3_plan.md (commit 0e67418)",
        "gate_note": "OFFLINE SIMULATION ONLY — NOT a live Spark run.",
        "patel_note": "Loosely adapted from Patel (2026, arXiv:2611.05892) with shuffle-join pi(x); LOQO conformal wrapper is our addition.",
        "inputs": {str(PLANS_PATH): sha256_file(PLANS_PATH), str(RUNS_PATH): sha256_file(RUNS_PATH), str(SPLITS_PATH): sha256_file(SPLITS_PATH)},
    })
    print(gdf[["hw_id", "method", "mode", "gate_inf_ms", "exec_sum_s", "total_sum_s", "cat_total_s", "pct_gated", "n_reg", "n_fail"]].to_string(index=False))


def main() -> int:
    run_items_1_and_2()
    run_item_3_offline_gate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
