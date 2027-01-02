"""Evaluate BD-04 v3 Items 6 & 7: TPC-DS SF1 subset (26/101 v0) & JOB unseen-workload subset (10/113).

Writes strictly to `results/csv/v3/`. Labels all results clearly as 'subset' with exact counts, failures, and timeouts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec

from bd04.base_model.data_stats import extract_table_raw_features, load_data_ae, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import read_jsonl
from bd04.few_shot_adapter.adapter import adapt_few_shot_affine, apply_affine_transform
from bd04.metrics.coverage import empirical_coverage, is_covered
from bd04.metrics.qerror import q_error, summarize_predictions
from bd04.plan_extractor.labels import aggregate_plan_labels
from bd04.uncertainty_model.conformal import apply_cqr_intervals, fit_cqr_offset
from bd04.uncertainty_model.train import build_quantile_model, predict_ensemble, train_quantile_member

OUT_DIR = Path("results/csv/v3")


def _dedup(plans: list[dict]) -> dict[tuple[str, str, str, str], dict]:
    idx: dict[tuple[str, str, str, str], dict] = {}
    for p in plans:
        k = (str(p["query_uid"]), str(p["plan_id"]), str(p["hw_id"]), str(p["alloc_id"]))
        if k not in idx:
            idx[k] = p
        else:
            om = sum(1 for n in idx[k]["nodes"] if float(n.get("est_rows", -1.0)) < 0)
            nm = sum(1 for n in p["nodes"] if float(n.get("est_rows", -1.0)) < 0)
            if nm < om:
                idx[k] = p
    return idx


def _eval_tpcds_subset() -> None:
    pp = Path("data/processed/tpcds_sf1_plans.jsonl")
    rp = Path("data/processed/tpcds_sf1_runs.parquet")
    if not (pp.exists() and rp.exists()):
        print("TPC-DS subset files missing; skipping.")
        return

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    base_seed = int(exp_cfg["seed"])
    n_members = int(model_cfg["ensemble"]["members"])
    target_cov = float(model_cfg["ensemble"]["coverage"])
    w2v_cfg = model_cfg["word2vec"]
    ae_cfg = model_cfg["data_ae"]
    aff_cfg = model_cfg["affine"]
    w2v_dim = int(w2v_cfg["dim"])

    runs = pd.read_parquet(rp)
    pidx = _dedup(read_jsonl(pp))
    max_n = max(len(p.get("nodes", [])) for p in pidx.values())
    if max_n > int(feat_cfg["max_nodes"]):
        import copy as _copy
        feat_cfg = _copy.deepcopy(feat_cfg)
        print(f"TPC-DS max plan nodes = {max_n} > 256; using local max_nodes={max_n} (no truncation, configs/features.yaml untouched)")
        feat_cfg["max_nodes"] = max_n
    labels = aggregate_plan_labels(runs, timeout_s_by_hw={"source": 120.0, "target": 120.0})
    tbl_raw = extract_table_raw_features(Path("data/parquet"), "tpcds", 1)

    for hw in ("source", "target"):
        sub = runs[runs["hw_id"] == hw]
        print(f"TPC-DS subset {hw}: rows={len(sub)}, q={sub.query_uid.nunique()}/26, statuses={sub.status.value_counts().to_dict()}, med_s={sub.latency_s.median():.3f}")

    if "target" not in set(runs["hw_id"]):
        print("No target TPC-DS rows collected; skipping adaptation eval.")
        return

    # 5-fold template-grouped split over the common completed templates
    common_q = sorted(set(runs[runs["hw_id"] == "source"]["query_uid"]) & set(runs[runs["hw_id"] == "target"]["query_uid"]))
    print(f"TPC-DS common queries (source & target): {len(common_q)}/26")
    rng = np.random.default_rng(base_seed)
    order = list(common_q)
    rng.shuffle(order)
    folds = [sorted(order[i::5]) for i in range(5)]

    rows = []
    for f in range(5):
        te_q = set(folds[f])
        va_q = set(folds[(f + 1) % 5])
        tr_q = set(common_q) - te_q - va_q
        # Use half of tr_q (K=5..10) as target calib_pool (strictly disjoint from te_q!)
        def _g(qset, hw, mode="eval"):
            s = labels[(labels["query_uid"].isin(qset)) & (labels["hw_id"] == hw)]
            if mode == "train": s = s[s["train_eligible"]]
            elif mode == "calib": s = s[s["calib_eligible"]]
            ps, ls = [], []
            for _, r in s.iterrows():
                k = (r["query_uid"], r["plan_id"], r["hw_id"], r["alloc_id"])
                if k in pidx:
                    ps.append(pidx[k]); ls.append(r.to_dict())
            return ps, ls

        tr_sp, tr_sl = _g(tr_q, "source", "train")
        va_sp, va_sl = _g(va_q, "source", "calib")
        te_tp, te_tl = _g(te_q, "target", "eval")
        cp_tp, cp_tl = _g(tr_q, "target", "calib")
        if not tr_sp or not va_sp or not te_tp:
            continue

        w2v = train_word2vec(tr_sp, dim=w2v_dim, window=int(w2v_cfg["window"]), min_count=int(w2v_cfg["min_count"]), epochs=int(w2v_cfg["epochs"]), seed=base_seed)
        _, tbl_emb = train_data_ae(tbl_raw, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=base_seed)
        def _b(ps): return collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for p in ps])

        tr_b, va_b, te_b = _b(tr_sp), _b(va_sp), _b(te_tp)
        tr_y = np.array([float(r["actual_s"]) for r in tr_sl], dtype=np.float32)
        va_y = np.array([float(r["actual_s"]) for r in va_sl], dtype=np.float32)
        tr_c = np.array([bool(r["is_censored"]) for r in tr_sl], dtype=bool)
        va_c = np.array([bool(r["is_censored"]) for r in va_sl], dtype=bool)
        members = []
        for mi in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            train_quantile_member(m, tr_b, tr_y, va_b, va_y, model_cfg=model_cfg, seed=base_seed + mi, max_epochs_override=int(model_cfg["train"]["max_epochs"]), train_is_censored=tr_c, val_is_censored=va_c)
            members.append(m)
        vq05, _, vq95, _ = predict_ensemble(members, va_b)
        qh, gs = fit_cqr_offset(np.log(np.maximum(va_y, 0.001)), vq05, vq95, coverage=target_cov)
        tq05, tq50, tq95, _ = predict_ensemble(members, te_b)
        ty = np.array([float(r["actual_s"]) for r in te_tl], dtype=np.float64)

        def _rec(mname, kval, lo_s, med_s, hi_s, gf):
            qe = q_error(med_s, ty); cv = is_covered(lo_s, hi_s, ty)
            for pr, lr, lo, med, hi, qv, ci in zip(te_tp, te_tl, lo_s, med_s, hi_s, qe, cv):
                rows.append({"subset_label": f"tpcds_sf1_subset_{len(common_q)}of101_v0", "fold": f, "method": mname, "K": kval,
                             "query_uid": pr["query_uid"], "plan_id": pr["plan_id"], "actual_s": float(lr["actual_s"]),
                             "lower_s": float(lo), "median_s": float(med), "upper_s": float(hi), "q_error": float(qv),
                             "covered": bool(ci), "guarantee": bool(gf), "status": lr["status"]})

        _rec("zero_shot", 0, *apply_cqr_intervals(tq05, tq50, tq95, qh), gs)
        if cp_tp:
            cp_q_all = sorted({p["query_uid"] for p in cp_tp})
            for kval in (5, 10):
                if len(cp_q_all) < kval:
                    continue
                chosen = set(cp_q_all[:kval])
                sub_p = [p for p in cp_tp if p["query_uid"] in chosen]
                sub_l = [l for p, l in zip(cp_tp, cp_tl) if p["query_uid"] in chosen]
                cq05, cq50, cq95, _ = predict_ensemble(members, _b(sub_p))
                cy_log = np.log(np.maximum([float(l["actual_s"]) for l in sub_l], 0.001))
                aff = adapt_few_shot_affine(cq05, cq50, cq95, cy_log, [p["query_uid"] for p in sub_p], qh,
                                            lambda_a=float(aff_cfg["lambda_a"]), lambda_b=float(aff_cfg["lambda_b"]), coverage=target_cov)
                aq05, aq50, aq95 = apply_affine_transform(tq05, tq50, tq95, aff["a"], aff["b"])
                _rec("few_shot_affine", kval, *apply_cqr_intervals(aq05, aq50, aq95, aff["qhat"]), aff["guarantee"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "item6_tpcds_subset_26q.csv", index=False)
    print("\n=== Item 6: TPC-DS SF1 Subset (26/101 v0, template-grouped 5-fold) ===")
    for (m, k), g in df.groupby(["method", "K"]):
        s = summarize_predictions(g["median_s"], g["actual_s"])
        cov = empirical_coverage(g["lower_s"], g["upper_s"], g["actual_s"])
        lw = float(np.mean(np.log(np.maximum(g["upper_s"], 1e-12) / np.maximum(g["lower_s"], 1e-12))))
        print(f"  {m:16s} K={k:2d} n={len(g):3d} qe={s['median_qerror']:.3f} p90={s['p90_qerror']:.3f} R2={s['r2']:+.3f} COR={s['pearson_cor']:+.3f} cov={cov:.3f} lw={lw:.3f}")


def _eval_job_subset() -> None:
    pp = Path("data/processed/job_subset_plans.jsonl")
    rp = Path("data/processed/job_subset_runs.parquet")
    if not (pp.exists() and rp.exists()):
        print("JOB subset files missing; skipping.")
        return

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    base_seed = int(exp_cfg["seed"])
    n_members = int(model_cfg["ensemble"]["members"])
    w2v_dim = int(model_cfg["word2vec"]["dim"])
    ae_cfg = model_cfg["data_ae"]

    runs = pd.read_parquet(rp)
    pidx = _dedup(read_jsonl(pp))
    max_n = max(len(p.get("nodes", [])) for p in pidx.values())
    if max_n > int(feat_cfg["max_nodes"]):
        import copy as _copy
        feat_cfg = _copy.deepcopy(feat_cfg)
        print(f"TPC-DS max plan nodes = {max_n} > 256; using local max_nodes={max_n} (no truncation, configs/features.yaml untouched)")
        feat_cfg["max_nodes"] = max_n
    labels = aggregate_plan_labels(runs, timeout_s_by_hw={"source": 120.0, "target": 120.0})

    for hw in sorted(runs["hw_id"].unique()):
        sub = runs[runs["hw_id"] == hw]
        print(f"JOB subset {hw}: rows={len(sub)}, q={sub.query_uid.nunique()}/10, statuses={sub.status.value_counts().to_dict()}, med_s={sub.latency_s.median():.3f}")

    # Unseen-workload evaluation using TPC-H SF1 trained v2 models (average predictions across 5 folds)
    ps, ls = [], []
    for _, r in labels.iterrows():
        k = (r["query_uid"], r["plan_id"], r["hw_id"], r["alloc_id"])
        if k in pidx:
            ps.append(pidx[k]); ls.append(r.to_dict())
    if not ps:
        print("No JOB plans matched.")
        return

    fold_preds = []
    for f in range(5):
        fd = Path(f"data/models_v2/fold{f}")
        bd = fd / "li2024" / f"seed{base_seed}"
        w2v = Word2Vec.load(str(bd / "w2v.model"))
        _, tbl_emb = load_data_ae(bd / "data_ae.pt", dims=ae_cfg["dims"])
        members = []
        for mi in range(n_members):
            m = build_quantile_model(feat_cfg, model_cfg)
            m.load_state_dict(torch.load(fd / "ensemble" / f"seed{base_seed + mi}" / "model.pt", map_location="cpu", weights_only=False))
            m.eval(); members.append(m)
        cal = config.read_json(fd / "calibrators.json") if hasattr(config, "read_json") else __import__("bd04.common.io", fromlist=["read_json"]).read_json(fd / "calibrators.json")
        b = collate_plans([encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=w2v_dim) for p in ps])
        q05, q50, q95, _ = predict_ensemble(members, b)
        lo, med, hi = apply_cqr_intervals(q05, q50, q95, float(cal["qhat_src"]))
        fold_preds.append((lo, med, hi))

    lo_avg = np.mean([fp[0] for fp in fold_preds], axis=0)
    med_avg = np.mean([fp[1] for fp in fold_preds], axis=0)
    hi_avg = np.mean([fp[2] for fp in fold_preds], axis=0)
    y = np.array([float(r["actual_s"]) for r in ls], dtype=np.float64)
    qe = q_error(med_avg, y); cv = is_covered(lo_avg, hi_avg, y)
    rows = []
    for pr, lr, lo, med, hi, qv, ci in zip(ps, ls, lo_avg, med_avg, hi_avg, qe, cv):
        rows.append({"subset_label": "job_unseen_subset_10of113_seed2026", "hw_id": lr["hw_id"], "query_uid": pr["query_uid"],
                     "plan_id": pr["plan_id"], "actual_s": float(lr["actual_s"]), "lower_s": float(lo),
                     "median_s": float(med), "upper_s": float(hi), "q_error": float(qv), "covered": bool(ci), "status": lr["status"]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "item7_job_unseen_10q.csv", index=False)
    print("\n=== Item 7: JOB Unseen-Workload Subset (10/113 seeded queries, TPC-H-trained ensemble) ===")
    for hw, g in df.groupby("hw_id"):
        s = summarize_predictions(g["median_s"], g["actual_s"])
        cov = empirical_coverage(g["lower_s"], g["upper_s"], g["actual_s"])
        lw = float(np.mean(np.log(np.maximum(g["upper_s"], 1e-12) / np.maximum(g["lower_s"], 1e-12))))
        print(f"  {hw:6s} n={len(g):3d} qe={s['median_qerror']:.3f} p90={s['p90_qerror']:.3f} R2={s['r2']:+.3f} COR={s['pearson_cor']:+.3f} cov={cov:.3f} lw={lw:.3f} statuses={g.status.value_counts().to_dict()}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--item", choices=["6", "7", "both"], default="both")
    args = parser.parse_args()
    if args.item in ("6", "both"):
        _eval_tpcds_subset()
    if args.item in ("7", "both"):
        _eval_job_subset()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
