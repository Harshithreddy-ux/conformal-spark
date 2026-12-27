"""Deterministic ID helpers following PROJECT_SPEC.md §6 and DATA_AND_SCHEMAS.md."""
from __future__ import annotations

import hashlib
import re

VALID_DATASETS = {"tpch", "tpcds", "job"}
VALID_HW_IDS = {"source", "target"}


def make_query_uid(dataset: str, sf: int, query_id: str, variant: int) -> str:
    """Return '{dataset}-sf{sf}-{query_id}-v{variant}'."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'; expected one of {sorted(VALID_DATASETS)}")
    if isinstance(sf, bool) or not isinstance(sf, int) or sf <= 0:
        raise ValueError(f"sf must be a positive int, got {sf!r}")
    if isinstance(variant, bool) or not isinstance(variant, int) or variant < 0:
        raise ValueError(f"variant must be a non-negative int, got {variant!r}")
    if not query_id or not isinstance(query_id, str):
        raise ValueError(f"query_id must be a non-empty str, got {query_id!r}")
    return f"{dataset}-sf{sf}-{query_id}-v{variant}"


def parse_template_id(dataset: str, query_id: str) -> str:
    """Extract template_id: TPC = query number (a/b share it); JOB = leading number."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'; expected one of {sorted(VALID_DATASETS)}")
    if not query_id or not isinstance(query_id, str):
        raise ValueError(f"query_id must be a non-empty str, got {query_id!r}")
    if dataset in {"tpch", "tpcds"}:
        m = re.match(r"^[qQ]?(\d+)[a-zA-Z]?$", query_id.strip())
    else:  # job
        m = re.match(r"^(\d+)[a-zA-Z]?$", query_id.strip())
    if not m:
        raise ValueError(f"Cannot parse template_id from dataset='{dataset}', query_id='{query_id}'")
    return m.group(1)


def make_split_group(dataset: str, template_id: str) -> str:
    """Return '{dataset}:{template_id}'."""
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'; expected one of {sorted(VALID_DATASETS)}")
    if not template_id or not isinstance(template_id, str):
        raise ValueError(f"template_id must be a non-empty str, got {template_id!r}")
    return f"{dataset}:{template_id}"


def make_plan_id(normalized_plan: str) -> str:
    """First 12 hex characters of SHA-1 of the normalized physical plan."""
    if not isinstance(normalized_plan, str) or not normalized_plan:
        raise ValueError("normalized_plan must be a non-empty string")
    return hashlib.sha1(normalized_plan.encode("utf-8")).hexdigest()[:12]


def make_run_key(query_uid: str, plan_id: str, hw_id: str, alloc_id: str, run_idx: int) -> str:
    """Full SHA-1 hex digest over (query_uid, plan_id, hw_id, alloc_id, run_idx)."""
    payload = f"{query_uid}|{plan_id}|{hw_id}|{alloc_id}|{run_idx}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()
