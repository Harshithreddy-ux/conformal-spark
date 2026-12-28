"""Strict YAML configuration loader and validator for BD-04.

Rejects unknown or missing keys across all seven config files in configs/.
Also provides `--emit-env` for Docker Compose resource configuration.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file has missing, unknown, or invalid keys/values."""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_exact_keys(mapping: Any, expected: set[str], ctx: str) -> dict[str, Any]:
    if not isinstance(mapping, Mapping):
        raise ConfigError(f"{ctx}: expected mapping, got {type(mapping).__name__}")
    actual = set(mapping.keys())
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ConfigError(f"{ctx}: missing required key(s): {missing}")
    if unknown:
        raise ConfigError(f"{ctx}: unknown key(s): {unknown}")
    return dict(mapping)


def _validate_hw(data: Any, path: str) -> dict[str, Any]:
    d = _check_exact_keys(
        data,
        {"hw_id", "run_mode", "storage", "network", "driver_memory_gb", "allocations", "primary_alloc"},
        path,
    )
    if d["hw_id"] not in {"source", "target"}:
        raise ConfigError(f"{path}: hw_id must be 'source' or 'target', got {d['hw_id']!r}")
    if d["run_mode"] not in {"docker", "cluster"}:
        raise ConfigError(f"{path}: run_mode must be 'docker' or 'cluster', got {d['run_mode']!r}")
    if not _is_int(d["driver_memory_gb"]) or d["driver_memory_gb"] <= 0:
        raise ConfigError(f"{path}: driver_memory_gb must be a positive int")

    storage = _check_exact_keys(
        d["storage"], {"tier", "read_mbps", "write_mbps", "throttle"}, f"{path}.storage"
    )
    if not isinstance(storage["tier"], str) or not storage["tier"]:
        raise ConfigError(f"{path}.storage: tier must be a non-empty string")
    if not _is_num(storage["read_mbps"]) or storage["read_mbps"] <= 0:
        raise ConfigError(f"{path}.storage: read_mbps must be > 0")
    if not _is_num(storage["write_mbps"]) or storage["write_mbps"] <= 0:
        raise ConfigError(f"{path}.storage: write_mbps must be > 0")
    if not isinstance(storage["throttle"], bool):
        raise ConfigError(f"{path}.storage: throttle must be a bool")

    network = _check_exact_keys(d["network"], {"gbps", "netem"}, f"{path}.network")
    if not _is_num(network["gbps"]) or network["gbps"] <= 0:
        raise ConfigError(f"{path}.network: gbps must be > 0")
    if not isinstance(network["netem"], bool):
        raise ConfigError(f"{path}.network: netem must be a bool")

    allocs = d["allocations"]
    if not isinstance(allocs, Mapping) or not allocs:
        raise ConfigError(f"{path}.allocations: must be a non-empty mapping")
    for alloc_id, alloc in allocs.items():
        a = _check_exact_keys(
            alloc,
            {"num_executors", "cores_per_executor", "executor_memory_gb", "shuffle_partitions"},
            f"{path}.allocations.{alloc_id}",
        )
        for k, v in a.items():
            if k == "executor_memory_gb":
                if not _is_num(v) or v <= 0:
                    raise ConfigError(f"{path}.allocations.{alloc_id}.{k}: must be a positive number")
            elif not _is_int(v) or v <= 0:
                raise ConfigError(f"{path}.allocations.{alloc_id}.{k}: must be a positive int")

    if d["primary_alloc"] not in allocs:
        raise ConfigError(
            f"{path}: primary_alloc {d['primary_alloc']!r} not in allocations {sorted(allocs)}"
        )
    return d


def _validate_features(data: Any, path: str) -> dict[str, Any]:
    d = _check_exact_keys(
        data,
        {"res_order", "res_max", "max_nodes", "max_log_rows", "max_log_bytes", "join_ops", "op_vocab"},
        path,
    )
    if not isinstance(d["res_order"], list) or len(d["res_order"]) != 12:
        raise ConfigError(f"{path}: res_order must be a list of length 12")
    if not all(isinstance(x, str) and x for x in d["res_order"]):
        raise ConfigError(f"{path}: res_order entries must be non-empty strings")
    if not isinstance(d["res_max"], list) or len(d["res_max"]) != 12:
        raise ConfigError(f"{path}: res_max must be a list of length 12")
    if not all(_is_num(x) and x > 0 for x in d["res_max"]):
        raise ConfigError(f"{path}: res_max entries must be positive numbers")
    for k in ("max_nodes", "max_log_rows", "max_log_bytes"):
        if not _is_int(d[k]) or d[k] <= 0:
            raise ConfigError(f"{path}.{k}: must be a positive int")
    for k in ("join_ops", "op_vocab"):
        if not isinstance(d[k], list) or not d[k] or not all(isinstance(x, str) and x for x in d[k]):
            raise ConfigError(f"{path}.{k}: must be a non-empty list of strings")
    return d


def _validate_hintsets(data: Any, path: str) -> dict[str, Any]:
    d = _check_exact_keys(data, {"common", "hintsets"}, path)
    if not isinstance(d["common"], Mapping):
        raise ConfigError(f"{path}.common: must be a mapping")
    hintsets = d["hintsets"]
    if not isinstance(hintsets, Mapping) or not hintsets:
        raise ConfigError(f"{path}.hintsets: must be a non-empty mapping")
    for name, spec in hintsets.items():
        s = _check_exact_keys(spec, {"conf", "hint"}, f"{path}.hintsets.{name}")
        if not isinstance(s["conf"], Mapping):
            raise ConfigError(f"{path}.hintsets.{name}.conf: must be a mapping")
        if s["hint"] is not None and not isinstance(s["hint"], str):
            raise ConfigError(f"{path}.hintsets.{name}.hint: must be string or null")
    return d


def _validate_workloads(data: Any, path: str) -> dict[str, Any]:
    d = _check_exact_keys(data, {"spark_tag", "datasets", "perturb"}, path)
    if not isinstance(d["spark_tag"], str) or not d["spark_tag"]:
        raise ConfigError(f"{path}.spark_tag: must be a non-empty string")
    datasets = _check_exact_keys(d["datasets"], {"tpch", "tpcds", "job"}, f"{path}.datasets")
    for ds_name, ds_cfg in datasets.items():
        c = _check_exact_keys(ds_cfg, {"sfs", "variants", "query_dir"}, f"{path}.datasets.{ds_name}")
        if not isinstance(c["sfs"], list) or not c["sfs"] or not all(_is_int(x) and x > 0 for x in c["sfs"]):
            raise ConfigError(f"{path}.datasets.{ds_name}.sfs: must be a non-empty list of positive ints")
        if not _is_int(c["variants"]) or c["variants"] < 1:
            raise ConfigError(f"{path}.datasets.{ds_name}.variants: must be an int >= 1")
        if not isinstance(c["query_dir"], str) or not c["query_dir"]:
            raise ConfigError(f"{path}.datasets.{ds_name}.query_dir: must be a non-empty string")
    perturb = _check_exact_keys(
        d["perturb"], {"date_shift_days", "numeric_low", "numeric_high"}, f"{path}.perturb"
    )
    if not _is_int(perturb["date_shift_days"]) or perturb["date_shift_days"] <= 0:
        raise ConfigError(f"{path}.perturb.date_shift_days: must be a positive int")
    if not _is_num(perturb["numeric_low"]) or not _is_num(perturb["numeric_high"]):
        raise ConfigError(f"{path}.perturb: numeric_low/high must be numbers")
    if perturb["numeric_low"] >= perturb["numeric_high"]:
        raise ConfigError(f"{path}.perturb: numeric_low must be < numeric_high")
    return d


def _validate_model(data: Any, path: str) -> dict[str, Any]:
    d = _check_exact_keys(
        data,
        {"word2vec", "data_ae", "encoder", "train", "ensemble", "affine", "head_finetune", "leap"},
        path,
    )
    _check_exact_keys(d["word2vec"], {"dim", "window", "min_count", "epochs"}, f"{path}.word2vec")
    _check_exact_keys(d["data_ae"], {"dims", "epochs", "lr"}, f"{path}.data_ae")
    _check_exact_keys(d["encoder"], {"lstm_hidden", "attn_dim", "dense", "dropout"}, f"{path}.encoder")
    _check_exact_keys(
        d["train"], {"lr", "weight_decay", "batch", "max_epochs", "patience", "grad_clip"}, f"{path}.train"
    )
    _check_exact_keys(d["ensemble"], {"members", "quantiles", "coverage"}, f"{path}.ensemble")
    _check_exact_keys(d["affine"], {"lambda_a", "lambda_b"}, f"{path}.affine")
    _check_exact_keys(d["head_finetune"], {"lr", "steps", "l2sp"}, f"{path}.head_finetune")
    _check_exact_keys(d["leap"], {"hidden", "min_rel_gap"}, f"{path}.leap")
    return d


def _validate_experiments(data: Any, path: str) -> dict[str, Any]:
    d = _check_exact_keys(
        data,
        {
            "seed",
            "folds",
            "val_template_fraction",
            "ks",
            "reps",
            "timeout_s",
            "warmup_runs",
            "measured_runs",
            "regression",
            "bootstrap_samples",
            "paper_reference",
        },
        path,
    )
    _check_exact_keys(d["regression"], {"ratio", "min_delta_s"}, f"{path}.regression")
    if not _is_int(d["seed"]):
        raise ConfigError(f"{path}.seed: must be an int")
    if not _is_int(d["folds"]) or d["folds"] < 2:
        raise ConfigError(f"{path}.folds: must be an int >= 2")
    if not _is_num(d["val_template_fraction"]) or not (0 < d["val_template_fraction"] < 1):
        raise ConfigError(f"{path}.val_template_fraction: must be in (0, 1)")
    if not isinstance(d["ks"], list) or not all(_is_int(k) and k >= 0 for k in d["ks"]):
        raise ConfigError(f"{path}.ks: must be a list of non-negative ints")
    for k in ("reps", "timeout_s", "warmup_runs", "measured_runs", "bootstrap_samples"):
        if not _is_int(d[k]) or d[k] < 1:
            raise ConfigError(f"{path}.{k}: must be a positive int")
    return d


_VALIDATORS = {
    "hw": _validate_hw,
    "features": _validate_features,
    "hintsets": _validate_hintsets,
    "workloads": _validate_workloads,
    "model": _validate_model,
    "experiments": _validate_experiments,
}


def infer_kind(path: str | Path) -> str:
    name = Path(path).name.lower()
    if name.startswith("hw_") and name.endswith(".yaml"):
        return "hw"
    stem = Path(path).stem.lower()
    if stem in _VALIDATORS:
        return stem
    raise ConfigError(f"Cannot infer config schema kind from filename '{name}'")


def load(path: str | Path, kind: str | None = None) -> dict[str, Any]:
    """Load and strictly validate a YAML config file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    schema_kind = kind or infer_kind(p)
    if schema_kind not in _VALIDATORS:
        raise ConfigError(f"Unknown config kind '{schema_kind}'; expected one of {sorted(_VALIDATORS)}")
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _VALIDATORS[schema_kind](raw, str(p))


def emit_env(hw_cfg: dict[str, Any], alloc_id: str) -> dict[str, str]:
    """Return environment variables for docker-compose from a validated hw config."""
    allocs = hw_cfg["allocations"]
    if alloc_id not in allocs:
        raise ConfigError(f"Allocation '{alloc_id}' not found in {hw_cfg['hw_id']}: {sorted(allocs)}")
    alloc = allocs[alloc_id]
    storage = hw_cfg["storage"]
    network = hw_cfg["network"]
    exec_mem_gb = alloc["executor_memory_gb"]
    exec_mem_flag = (
        f"{int(exec_mem_gb)}g"
        if float(exec_mem_gb).is_integer()
        else f"{int(round(float(exec_mem_gb) * 1024))}m"
    )
    worker_mem_limit_mb = int((exec_mem_gb + 1.5) * 1024)
    return {
        "BD04_HW_ID": hw_cfg["hw_id"],
        "BD04_RUN_MODE": hw_cfg["run_mode"],
        "BD04_ALLOC_ID": alloc_id,
        "BD04_NUM_EXECUTORS": str(alloc["num_executors"]),
        "BD04_CORES_PER_EXECUTOR": str(alloc["cores_per_executor"]),
        "BD04_EXECUTOR_MEMORY_GB": str(exec_mem_gb),
        "BD04_EXECUTOR_MEM_FLAG": exec_mem_flag,
        "BD04_WORKER_MEM_LIMIT": f"{worker_mem_limit_mb}m",
        "BD04_DRIVER_MEMORY_GB": str(hw_cfg["driver_memory_gb"]),
        "BD04_SHUFFLE_PARTITIONS": str(alloc["shuffle_partitions"]),
        "BD04_STORAGE_TIER": storage["tier"],
        "BD04_STORAGE_THROTTLE": "1" if storage["throttle"] else "0",
        "BD04_READ_BPS": str(int(storage["read_mbps"] * 1024 * 1024)),
        "BD04_WRITE_BPS": str(int(storage["write_mbps"] * 1024 * 1024)),
        "BD04_NET_GBPS": str(network["gbps"]),
        "BD04_NET_NETEM": "1" if network["netem"] else "0",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BD-04 config utility")
    parser.add_argument("--emit-env", metavar="HW_YAML", help="Emit shell env vars for docker-compose")
    parser.add_argument("--alloc", help="Allocation ID (e.g. S1, S2, S3, T1)")
    parser.add_argument("--validate", metavar="YAML", help="Validate a config file")
    args = parser.parse_args(argv)

    if args.emit_env:
        cfg = load(args.emit_env, kind="hw")
        alloc_id = args.alloc or cfg["primary_alloc"]
        for k, v in emit_env(cfg, alloc_id).items():
            print(f"{k}={v}")
        return 0
    if args.validate:
        load(args.validate)
        print(f"OK: {args.validate}")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
