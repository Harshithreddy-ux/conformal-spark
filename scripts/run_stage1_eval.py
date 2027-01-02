"""Stage 1: Retrain Li et al.-style base model + M=5 quantile ensemble + CQR on fresh S1_dev TPC-H SF1 v0..v4 data.

Outputs go strictly to `results/csv/v2/` and `data/models_v2/` so old `a106373` CSVs remain untouched.
Compares OLD (`a106373`, source) vs NEW (`v2`, S1_dev) on R2, Pearson COR, Q-error, and empirical coverage.
Also computes train/val-only diagnostics and exits with code 2 if R2 or COR is not clearly positive (STOP gate).
"""
from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bd04.base_model.data_stats import extract_table_raw_features, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.train import build_base_model, save_artifacts, train_base_model
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import git_sha, read_jsonl, sha256_file, utc_now_iso, write_json
from bd04.metrics.coverage import empirical_coverage, is_covered, log_width
from bd04.metrics.qerror import abs_rel_error, q_error, summarize_predictions
from bd04.plan_extractor.labels import aggregate_plan_labels, summarize_missing_stats
from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset
from bd04.uncertainty_model.train import (
    build_quantile_model,
    predict_ensemble,
    save_ensemble_member,
    train_quantile_member,
)

OUT_DIR = Path("results/csv/v2")
MODELS_DIR = Path("data/models_v2")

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


def _old_source_snapshot() -> dict[str, dict[str, float]]:
    snap: dict[str, dict[str, float]] = {}
    try:
        raw2 = subprocess.check_output(["git", "show", "a106373:results/csv/exp2_uncertainty_calibration.csv"], text=True)
        d2 = pd.read_csv(io.StringIO(raw2))
        s2 = d2[d2["hw_id"] == "source"]
        for m, g in s2.groupby("method"):
            st = summarize_predictions(g["median_s"].astype(float), g["actual_s"].astype(float))
            cov = empirical_coverage(g["lower_s"].astype(float), g["upper_s"].astype(float), g["actual_s"].astype(float)) if m != "li2024" else float("nan")
            snap[m] = {**st, "cov": cov}
    except Exception:
        pass
    return snap


def main() -> int:
    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    base_seed = int(exp_cfg["seed"])
    n_members = int(model_cfg["ensemble"]["members"])
    target_cov = float(model_cfg["ensemble"]["coverage"])
    max_epochs = int(model_cfg["train"]["max_epochs"])
    timeout_s = float(exp_cfg["timeout_s"])

    plans_path = Path("data/processed/plans_v2.jsonl")
    runs_path = Path("data/processed/runs_v2.parquet")
    splits_path = Path("data/processed/splits_sf1.csv")

    plan_index = _dedup_plans(read_jsonl(plans_path))
    runs = pd.read_parquet(runs_path)
    runs_src = runs[runs["hw_id"] == "source"].copy()
    splits = pd.read_csv(splits_path)

    src_plans = [p for k, p in plan_index.items() if k[2] == "source"]
    miss_stats = summarize_missing_stats(src_plans)
    print("Stage 1 missing stats (source):", miss_stats)

    labels = aggregate_plan_labels(runs_src, timeout_s_by_hw={"source": timeout_s, "target": timeout_s})
    print(f"Stage 1 source labels: total={len(labels)}, ok={(labels['status']=='ok').sum()}, failed={(labels['status']=='failed').sum()}, timeout={(labels['status']=='timeout').sum()}")

    tbl_raw = extract_table_raw_features(Path("data/parquet"), "tpch", 1)
    old_snap = _old_source_snapshot()

    ts = utc_now_iso()
    sha = git_sha()
    run_id = f"stage1-s1dev-{ts.replace(':', '').replace('-', '')}"
    common_inputs = {
        str(plans_path): sha256_file(plans_path),
        str(runs_path): sha256_file(runs_path),
        str(splits_path): sha256_file(splits_path),
    }

    exp1_rows: list[dict[str, object]] = []
    exp2_rows: list[dict[str, object]] = []
    tv_diags: list[dict[str, object]] = []

    for fold in range(5):
        print(f"\n--- Stage 1 Fold {fold}/4 ---")
        f_sp = splits[splits["fold"] == fold]
        train_q = set(f_sp[f_sp["role"] == "train"]["query_uid"])
        val_q = set(f_sp[f_sp["role"] == "val"]["query_uid"])
        test_q = set(f_sp[f_sp["role"] == "test"]["query_uid"])

        def _gather(qset: set[str], *, require_train: bool = False, require_calib: bool = False):
            ps, ls = [], []
            sub = labels[labels["query_uid"].isin(qset)]
            if require_train:
                sub = sub[sub["train_eligible"]]
            if require_calib:
                sub = sub[sub["calib_eligible"]]
            for _, row in sub.iterrows():
                key = (row["query_uid"], row["plan_id"], row["hw_id"], row["alloc_id"])
                if key in plan_index:
                    ps.append(plan_index[key])
                    ls.append(row.to_dict())
            return ps, ls

        tr_p, tr_l = _gather(train_q, require_train=True)
        va_p, va_l = _gather(val_q, require_calib=True)
        te_p, te_l = _gather(test_q)  # keep failed & timeout in evaluation!
        print(f"  tr={len(tr_p)} ({len(train_q)}q), va={len(va_p)} ({len(val_q)}q), te={len(te_p)} ({len(test_q)}q)")

        w2v_cfg = model_cfg["word2vec"]
        w2v = train_word2vec(tr_p, dim=int(w2v_cfg["dim"]), window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
        ae_cfg = model_cfg["data_ae"]
        ae, tbl_emb = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)

        def _batch(ps: list[dict]) -> dict[str, torch.Tensor]:
            return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in ps])

        tr_b, va_b, te_b = _batch(tr_p), _batch(va_p), _batch(te_p)
        tr_y = np.array([float(r["actual_s"]) for r in tr_l], dtype=np.float32)
        va_y = np.array([float(r["actual_s"]) for r in va_l], dtype=np.float32)
        te_y = np.array([float(r["actual_s"]) for r in te_l], dtype=np.float64)
        tr_cens = np.array([bool(r["is_censored"]) for r in tr_l], dtype=bool)
        va_cens = np.array([bool(r["is_censored"]) for r in va_l], dtype=bool)

        # Base model (Li et al.-style)
        base_m = build_base_model(feat_cfg, model_cfg)
        b_info = train_base_model(
            base_m, tr_b, tr_y, va_b, va_y,
            model_cfg=model_cfg, seed=base_seed, max_epochs_override=max_epochs,
            train_is_censored=tr_cens,
        )
        save_artifacts(
            MODELS_DIR / f"fold{fold}/li2024/seed{base_seed}",
            base_m, w2v, ae, tbl_emb,
            {"fold": fold, "seed": base_seed, "timestamp_utc": ts, "dataset": "tpch_sf1_v0_v4_s1dev", "epochs_run": b_info["epochs_run"]},
        )
        base_m.eval()
        with torch.no_grad():
            tr_pred = np.exp(np.clip(base_m(**tr_b).cpu().numpy(), -10.0, 12.0))
            va_pred = np.exp(np.clip(base_m(**va_b).cpu().numpy(), -10.0, 12.0))
            te_pred = np.exp(np.clip(base_m(**te_b).cpu().numpy(), -10.0, 12.0))

        tr_s = summarize_predictions(tr_pred, tr_y)
        va_s = summarize_predictions(va_pred, va_y)
        tv_diags.append({
            "fold": fold,
            "epochs_run": b_info["epochs_run"],
            "tr_med_qe": round(tr_s["median_qerror"], 3),
            "tr_r2": round(tr_s["r2"], 3),
            "tr_cor": round(tr_s["pearson_cor"], 3),
            "va_med_qe": round(va_s["median_qerror"], 3),
            "va_r2": round(va_s["r2"], 3),
            "va_cor": round(va_s["pearson_cor"], 3),
        })
        print(f"  li2024 diag: ep={b_info['epochs_run']} | TR qe={tr_s['median_qerror']:.3f} R2={tr_s['r2']:.3f} COR={tr_s['pearson_cor']:.3f} | VA qe={va_s['median_qerror']:.3f} R2={va_s['r2']:.3f} COR={va_s['pearson_cor']:.3f}")

        b_qe = q_error(te_pred, te_y)
        b_re = abs_rel_error(te_pred, te_y)
        for p_rec, l_rec, pv, qv, rv in zip(te_p, te_l, te_pred, b_qe, b_re):
            exp1_rows.append({
                "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                "fold": fold, "run_mode": l_rec["run_mode"], "method": "li2024",
                "dataset": "tpch", "sf": 1, "split_group": f"tpch:{p_rec['template_id']}",
                "query_uid": p_rec["query_uid"], "plan_id": p_rec["plan_id"],
                "hw_id": l_rec["hw_id"], "alloc_id": l_rec["alloc_id"],
                "actual_s": float(l_rec["actual_s"]), "pred_s": float(pv),
                "q_error": float(qv), "abs_rel_error": float(rv), "status": l_rec["status"],
            })
            exp2_rows.append({
                "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                "fold": fold, "run_mode": l_rec["run_mode"], "method": "li2024",
                "dataset": "tpch", "sf": 1, "split_group": f"tpch:{p_rec['template_id']}",
                "query_uid": p_rec["query_uid"], "plan_id": p_rec["plan_id"],
                "hw_id": l_rec["hw_id"], "alloc_id": l_rec["alloc_id"],
                "actual_s": float(l_rec["actual_s"]), "lower_s": "", "median_s": float(pv),
                "upper_s": "", "q_error": float(qv), "covered": "", "log_width": "",
                "epistemic_std": "", "guarantee": "", "status": l_rec["status"],
            })

        # M=5 Quantile Deep Ensemble + Split CQR
        members = []
        for m_idx in range(n_members):
            ms = base_seed + m_idx
            m = build_quantile_model(feat_cfg, model_cfg)
            info = train_quantile_member(
                m, tr_b, tr_y, va_b, va_y,
                model_cfg=model_cfg, seed=ms, max_epochs_override=max_epochs,
                train_is_censored=tr_cens, val_is_censored=va_cens,
            )
            save_ensemble_member(MODELS_DIR / f"fold{fold}/ensemble/seed{ms}", m, {"fold": fold, **info})
            members.append(m)

        va_q05, _, va_q95, _ = predict_ensemble(members, va_b)
        qhat_src, g_src = fit_cqr_offset(np.log(np.maximum(va_y, 0.001)), va_q05, va_q95, coverage=target_cov)
        write_json(MODELS_DIR / f"fold{fold}/calibrators.json", {"qhat_src": float(qhat_src), "guarantee_src": bool(g_src)})

        te_q05, te_q50, te_q95, te_epi = predict_ensemble(members, te_b)
        for mname, off, gf in (("ensemble_raw", 0.0, ""), ("ensemble_cqr", qhat_src, str(g_src).lower())):
            lo_s, med_s, hi_s = apply_cqr_intervals(te_q05, te_q50, te_q95, off)
            qe = q_error(med_s, te_y)
            cv = is_covered(lo_s, hi_s, te_y)
            lw = log_width(lo_s, hi_s)
            for p_rec, l_rec, lo, med, hi, qv, cov_i, lw_i, ep_i in zip(te_p, te_l, lo_s, med_s, hi_s, qe, cv, lw, te_epi):
                exp2_rows.append({
                    "run_id": run_id, "timestamp_utc": ts, "git_sha": sha, "seed": base_seed,
                    "fold": fold, "run_mode": l_rec["run_mode"], "method": mname,
                    "dataset": "tpch", "sf": 1, "split_group": f"tpch:{p_rec['template_id']}",
                    "query_uid": p_rec["query_uid"], "plan_id": p_rec["plan_id"],
                    "hw_id": l_rec["hw_id"], "alloc_id": l_rec["alloc_id"],
                    "actual_s": float(l_rec["actual_s"]), "lower_s": float(lo), "median_s": float(med),
                    "upper_s": float(hi), "q_error": float(qv), "covered": bool(cov_i),
                    "log_width": float(lw_i), "epistemic_std": float(ep_i), "guarantee": gf, "status": l_rec["status"],
                })

    meta = {
        "run_id": run_id,
        "timestamp_utc": ts,
        "dataset": "tpch_sf1_v0_v4_s1dev",
        "missing_stats": miss_stats,
        "train_val_diagnostics": tv_diags,
        "inputs": common_inputs,
    }
    _write_csv(OUT_DIR / "exp1_base_reproduction.csv", EXP1_HDR, exp1_rows, meta)
    _write_csv(OUT_DIR / "exp2_uncertainty_calibration.csv", EXP2_HDR, exp2_rows, meta)

    df2 = pd.DataFrame(exp2_rows)
    print("\n================ STAGE 1: OLD (a106373 source) VS NEW (v2 S1_dev) ================")
    gate_fail = False
    for m in ("li2024", "ensemble_raw", "ensemble_cqr"):
        g = df2[df2["method"] == m]
        s = summarize_predictions(g["median_s"].astype(float), g["actual_s"].astype(float))
        cov = empirical_coverage(g["lower_s"].astype(float), g["upper_s"].astype(float), g["actual_s"].astype(float)) if m != "li2024" else float("nan")
        old = old_snap.get(m, {})
        print(
            f"  {m:13s} | OLD (n=85): qe={old.get('median_qerror', float('nan')):.3f} R2={old.get('r2', float('nan')):+.3f} COR={old.get('pearson_cor', float('nan')):+.3f} cov={old.get('cov', float('nan')):.3f}"
            f"  -->  NEW (n={len(g)}): qe={s['median_qerror']:.3f} p90={s['p90_qerror']:.3f} p99={s['p99_qerror']:.3f} RE={s['mean_re']:.3f} MSE={s['mse']:.2f} R2={s['r2']:+.3f} COR={s['pearson_cor']:+.3f} cov={cov:.3f}"
        )
        # Check ok-only R2/COR too (timeout/skew diagnostic)
        g_ok = g[g["status"] == "ok"]
        if len(g_ok) > 10:
            s_ok = summarize_predictions(g_ok["median_s"].astype(float), g_ok["actual_s"].astype(float))
            print(f"    (ok-only n={len(g_ok)}): qe={s_ok['median_qerror']:.3f} R2={s_ok['r2']:+.3f} COR={s_ok['pearson_cor']:+.3f}")
        if m == "li2024" and (s["r2"] <= 0.1 or s["pearson_cor"] <= 0.2):
            gate_fail = True

    print("\n[Log-space R2 / COR check (matches training objective)]")
    for m in ("li2024", "ensemble_cqr"):
        g = df2[df2["method"] == m]
        yl = np.log(np.maximum(g["actual_s"].astype(float).values, 0.001))
        pl = np.log(np.maximum(g["median_s"].astype(float).values, 0.001))
        ss_res = float(np.sum((yl - pl) ** 2))
        ss_tot = float(np.sum((yl - yl.mean()) ** 2))
        r2_log = 1.0 - ss_res / max(ss_tot, 1e-12)
        cor_log = float(np.corrcoef(yl, pl)[0, 1]) if np.std(pl) > 1e-12 else 0.0
        print(f"  {m:13s} (log-s): R2={r2_log:+.3f} COR={cor_log:+.3f}")

    print("\n[Per-Fold Train/Val Diagnostics (for Stage 1 diagnosis, no test peeking)]")
    for d in tv_diags:
        print(" ", d)

    if gate_fail:
        print("\nSTOP GATE TRIGGERED: Stage 1 li2024 raw-scale R2 <= 0.1 or COR <= 0.2. Stop and inspect train/val diagnostics!")
        return 2
    print("\nSTAGE 1 GATE PASSED: R2 and COR are clearly positive.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
