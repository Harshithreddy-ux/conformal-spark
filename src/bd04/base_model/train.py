"""Training loop and artifact persistence for the Li et al. (2024) / RAAL base model.

Follows ARCHITECTURE.md §2.2:
  - Loss: MSE on ln(latency_s)
  - Optimizer: AdamW lr=1e-3, weight_decay=1e-4, batch=64, max_epochs=100, patience=10 on val median Q-error, grad_clip=1.0
  - Artifacts: data/models/fold{f}/li2024/seed{s}/{model.pt,w2v.model,data_ae.pt,meta.json}
  - Supports `--fixture --overfit 32` for unit-test/smoke verification (synthetic fixture only, never writes to data/processed/ or results/csv/).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from gensim.models import Word2Vec

from bd04.base_model.data_stats import save_data_ae, train_data_ae
from bd04.base_model.features import collate_plans, encode_plan
from bd04.base_model.model import BaseCostModel, PointHead, RAALEncoder
from bd04.base_model.word2vec import train_word2vec
from bd04.common import config
from bd04.common.io import utc_now_iso, write_json
from bd04.common.seed import set_seed
from bd04.metrics.qerror import q_error


def build_base_model(feat_cfg: dict[str, Any], model_cfg: dict[str, Any]) -> BaseCostModel:
    enc_cfg = model_cfg["encoder"]
    w2v_dim = int(model_cfg["word2vec"]["dim"])
    data_emb_dim = int(model_cfg["data_ae"]["dims"][-1])
    encoder = RAALEncoder(
        sem_dim=w2v_dim,
        op_dim=len(feat_cfg["op_vocab"]),
        max_nodes=int(feat_cfg["max_nodes"]),
        node_stats_dim=4 + data_emb_dim,
        plan_joins_dim=len(feat_cfg["join_ops"]),
        res_dim=len(feat_cfg["res_order"]),
        lstm_hidden=int(enc_cfg["lstm_hidden"]),
        attn_dim=int(enc_cfg["attn_dim"]),
        dense=(int(enc_cfg["dense"][0]), int(enc_cfg["dense"][1])),
        dropout=float(enc_cfg["dropout"]),
    )
    head = PointHead(emb_dim=int(enc_cfg["dense"][1]))
    return BaseCostModel(encoder=encoder, head=head)


def make_synthetic_fixture(n_samples: int, feat_cfg: dict[str, Any], seed: int = 2026) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Create a deterministic synthetic plan fixture for --fixture unit-test runs ONLY (is_fixture=true)."""
    rng = np.random.default_rng(seed)
    res_order = feat_cfg["res_order"]
    plans: list[dict[str, Any]] = []
    latencies: list[float] = []

    ops = ["FileScan parquet", "Filter", "Project", "SortMergeJoin", "BroadcastHashJoin", "HashAggregate"]
    for i in range(n_samples):
        n_leaves = 2
        est_r0 = float(10 ** rng.uniform(2, 6))
        est_r1 = float(10 ** rng.uniform(2, 6))
        join_op = ops[3] if (i % 2 == 0) else ops[4]
        nodes = [
            {"idx": 0, "op": "FileScan", "text": f"FileScan orders rows={int(est_r0)}", "children": [], "est_rows": est_r0, "est_bytes": est_r0 * 100.0, "tables": ["orders"]},
            {"idx": 1, "op": "FileScan", "text": f"FileScan lineitem rows={int(est_r1)}", "children": [], "est_rows": est_r1, "est_bytes": est_r1 * 120.0, "tables": ["lineitem"]},
            {"idx": 2, "op": join_op, "text": f"{join_op} [orderkey#1], [orderkey#2]", "children": [0, 1], "est_rows": max(est_r0, est_r1), "est_bytes": (est_r0 + est_r1) * 50.0, "tables": []},
            {"idx": 3, "op": "HashAggregate", "text": "HashAggregate keys=[mktsegment#3]", "children": [2], "est_rows": max(1.0, est_r0 / 10.0), "est_bytes": est_r0 * 2.0, "tables": []},
        ]
        # Synthetic latency smoothly related to rows, join operator, and executor count
        n_exec = float(rng.choice([2, 4]))
        res = {k: 1.0 for k in res_order}
        res.update(
            {
                "num_executors": n_exec,
                "cores_per_executor": 4.0 if n_exec == 2 else 2.0,
                "executor_memory_gb": 8.0 if n_exec == 2 else 4.0,
                "driver_memory_gb": 4.0,
                "total_cores": 8.0,
                "total_executor_memory_gb": 16.0,
                "disk_read_mbps": 2000.0,
                "disk_write_mbps": 1200.0,
                "net_gbps": 10.0,
                "storage_is_nvme": 1.0,
                "shuffle_partitions": 64.0,
                "data_size_gb": 1.0,
            }
        )
        plans.append(
            {
                "query_uid": f"tpch-sf1-q{(i % 22) + 1}-v0",
                "plan_id": f"{i:012x}",
                "resources": res,
                "nodes": nodes,
                "is_fixture": True,
            }
        )
        log_lat = 0.35 * np.log1p(est_r0 + est_r1) - 0.15 * np.log(n_exec) + (0.4 if i % 2 == 0 else 0.0) - 2.0
        latencies.append(float(np.exp(log_lat)))

    return plans, np.asarray(latencies, dtype=np.float32)


def _eval_median_qerror(model: BaseCostModel, batch: dict[str, torch.Tensor], actual_s: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        pred_log = model(**batch).cpu().numpy()
    pred_s = np.exp(np.clip(pred_log, -10.0, 12.0))
    return float(np.percentile(q_error(pred_s, actual_s), 50, method="linear"))


def censored_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_censored: torch.Tensor | None = None,
) -> torch.Tensor:
    """MSE for uncensored rows; lower-bound hinge MSE for timeout-censored rows."""
    if is_censored is None:
        return torch.mean((pred - target) ** 2)
    uncens = ~is_censored
    err = torch.where(uncens, pred - target, torch.clamp(target - pred, min=0.0))
    return torch.mean(err ** 2)


def train_base_model(
    model: BaseCostModel,
    train_batch: dict[str, torch.Tensor],
    train_actual_s: np.ndarray,
    val_batch: dict[str, torch.Tensor] | None,
    val_actual_s: np.ndarray | None,
    *,
    model_cfg: dict[str, Any],
    seed: int = 2026,
    max_epochs_override: int | None = None,
    train_is_censored: np.ndarray | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train BaseCostModel with (censored) MSE on ln(latency_s), AdamW, grad clipping, and early stopping."""
    set_seed(seed)
    tr_cfg = model_cfg["train"]
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    batch_size = int(tr_cfg["batch"])
    max_epochs = int(max_epochs_override if max_epochs_override is not None else tr_cfg["max_epochs"])
    patience = int(tr_cfg["patience"])
    grad_clip = float(tr_cfg["grad_clip"])

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    y_train_log = torch.from_numpy(np.log(np.maximum(train_actual_s, 0.001)).astype(np.float32)).to(device)
    cens_t = (
        torch.from_numpy(np.asarray(train_is_censored, dtype=bool)).to(device)
        if train_is_censored is not None
        else None
    )
    n_train = y_train_log.size(0)
    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            mb = {k: v[idx].to(device) for k, v in train_batch.items()}
            yb = y_train_log[idx]
            cb = cens_t[idx] if cens_t is not None else None
            opt.zero_grad()
            pred = model(**mb)
            loss = censored_mse_loss(pred, yb, cb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            epoch_loss += float(loss.item())
            steps += 1

        train_eval_batch = {k: v.to(device) for k, v in train_batch.items()}
        train_med_qe = _eval_median_qerror(model, train_eval_batch, train_actual_s)

        if val_batch is not None and val_actual_s is not None:
            v_eval_batch = {k: v.to(device) for k, v in val_batch.items()}
            val_med_qe = _eval_median_qerror(model, v_eval_batch, val_actual_s)
            metric = val_med_qe
        else:
            val_med_qe = train_med_qe
            metric = train_med_qe

        history.append({"epoch": float(epoch), "mse_log": epoch_loss / max(steps, 1), "train_med_qe": train_med_qe, "val_med_qe": val_med_qe})
        if metric < best_val:
            best_val = metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if val_batch is not None and stale >= patience:
                break

    model.load_state_dict(best_state)
    return {"best_median_qerror": best_val, "epochs_run": len(history), "history": history}


def save_artifacts(
    out_dir: Path,
    model: BaseCostModel,
    w2v: Word2Vec,
    ae,
    table_embeddings: dict[str, np.ndarray],
    meta: dict[str, Any],
) -> None:
    """Save {model.pt, w2v.model, data_ae.pt, meta.json}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    w2v.save(str(out_dir / "w2v.model"))
    save_data_ae(ae, table_embeddings, out_dir / "data_ae.pt")
    write_json(out_dir / "meta.json", meta)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train Li et al. (2024) / RAAL base model")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--fixture", action="store_true", help="Use synthetic in-memory fixture (unit-test only)")
    parser.add_argument("--overfit", type=int, default=32, help="Number of fixture samples to overfit")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    feat_cfg = config.load("configs/features.yaml")
    model_cfg = config.load("configs/model.yaml")
    exp_cfg = config.load("configs/experiments.yaml")
    seed = int(args.seed if args.seed is not None else exp_cfg["seed"])

    if not args.fixture:
        print(
            "ERROR: Real training requires collected data/processed/plans.jsonl and runs.parquet "
            "from the Docker Spark cluster. Run with --fixture --overfit 32 for synthetic unit check."
        )
        return 1

    print(f"[FIXTURE DRY-RUN | is_fixture=true] Overfitting {args.overfit} synthetic samples (fold={args.fold}, seed={seed})...")
    plans, actual_s = make_synthetic_fixture(args.overfit, feat_cfg, seed=seed)
    w2v_cfg = model_cfg["word2vec"]
    w2v = train_word2vec(
        plans,
        dim=int(w2v_cfg["dim"]),
        window=int(w2v_cfg["window"]),
        min_count=int(w2v_cfg["min_count"]),
        epochs=int(w2v_cfg["epochs"]),
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    table_vecs = {"orders": rng.normal(size=(32,)).astype(np.float32), "lineitem": rng.normal(size=(32,)).astype(np.float32)}
    ae_cfg = model_cfg["data_ae"]
    ae, tbl_emb = train_data_ae(table_vecs, dims=ae_cfg["dims"], epochs=int(ae_cfg["epochs"]), lr=float(ae_cfg["lr"]), seed=seed)

    encoded = [encode_plan(p, w2v, tbl_emb, feat_cfg, w2v_dim=int(w2v_cfg["dim"])) for p in plans]
    batch = collate_plans(encoded)
    model = build_base_model(feat_cfg, model_cfg)
    # Disable dropout strictly in --fixture --overfit sanity mode; real training uses configs/model.yaml (0.1)
    model.encoder.drop.p = 0.0
    stats = train_base_model(model, batch, actual_s, None, None, model_cfg=model_cfg, seed=seed, max_epochs_override=600)

    train_med_qe = _eval_median_qerror(model, batch, actual_s)
    print(f"Fixture overfit completed in {stats['epochs_run']} epochs | train median Q-error = {train_med_qe:.4f}")
    if args.out_dir is not None:
        save_artifacts(
            args.out_dir,
            model,
            w2v,
            ae,
            tbl_emb,
            meta={"is_fixture": True, "fold": args.fold, "seed": seed, "train_med_qe": train_med_qe, "timestamp_utc": utc_now_iso()},
        )
    assert train_med_qe < 1.10, f"Expected overfit median Q-error < 1.10, got {train_med_qe:.4f}"
    print("PASS: training median Q-error < 1.10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
