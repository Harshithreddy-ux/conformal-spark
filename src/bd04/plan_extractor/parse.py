"""Spark physical plan parsing and normalization (ARCHITECTURE.md §1.2)."""
from __future__ import annotations

import re
from typing import Any

from bd04.common.ids import make_plan_id

_EXPR_ID_RE = re.compile(r"#\d+")
_PLAN_ID_RE = re.compile(r"\bplan_id=\d+\b")
_WS_RE = re.compile(r"\s+")
_TRUNC_FILTER_RE = re.compile(r"\b(DataFilters|PushedFilters): \[[^\]]*\.\.\.")
_TABLE_SCAN_RE = re.compile(r"\b(?:FileScan\s+\w+|Scan\s+\w+|Relation)\s+([a-zA-Z0-9_]+\.[a-zA-Z0-9_]+|[a-zA-Z0-9_]+)")


def normalize_node_text(text: str) -> str:
    """Remove expression IDs (#123, plan_id=45), stabilize Spark ellipsis truncation, and collapse whitespace."""
    cleaned = _EXPR_ID_RE.sub("", text)
    cleaned = _PLAN_ID_RE.sub("", cleaned)
    # Spark's FileSourceScanExec abbreviates DataFilters/PushedFilters at 100 chars *before*
    # expression IDs are stripped, so growing exprId widths shift the '...' cut point.
    cleaned = _TRUNC_FILTER_RE.sub(r"\1: [...", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def compute_normalized_plan_string(nodes: list[dict[str, Any]]) -> str:
    """Pre-order join of 'depth|text' from a post-order node list."""
    if not nodes:
        raise ValueError("Cannot compute normalized plan string from empty node list")
    root_idx = len(nodes) - 1
    lines: list[str] = []

    def _visit(idx: int, depth: int) -> None:
        node = nodes[idx]
        lines.append(f"{depth}|{node['text']}")
        for child_idx in node.get("children", []):
            _visit(child_idx, depth + 1)

    _visit(root_idx, 0)
    return "\n".join(lines)


def plan_id_from_nodes(nodes: list[dict[str, Any]]) -> str:
    return make_plan_id(compute_normalized_plan_string(nodes))


def _extract_tables_from_text(op: str, text: str) -> list[str]:
    if "Scan" not in op and "Relation" not in op:
        return []
    m = _TABLE_SCAN_RE.search(text)
    if not m:
        return []
    raw = m.group(1)
    # Keep unqualified table name if db-qualified
    return [raw.split(".")[-1].lower()]


def _safe_stats(plan_node, *, force_cbo: bool = False, visited_lps: list[Any] | None = None) -> tuple[float, float]:
    """Read est_rows and est_bytes from logicalLink().get().stats() when defined, else -1.

    When `force_cbo=True`, caller has temporarily set `spark.sql.cbo.enabled=true` so
    Catalyst populates `rowCount()` from ANALYZE TABLE statistics without altering the
    already-built physical plan. Visited logical plans are recorded so their stats cache
    can be invalidated after restoring `spark.sql.cbo.enabled`.
    """
    try:
        link_opt = plan_node.logicalLink()
        if link_opt is not None and link_opt.isDefined():
            lp = link_opt.get()
            if force_cbo:
                lp.invalidateStatsCache()
                if visited_lps is not None:
                    visited_lps.append(lp)
            stats = lp.stats()
            est_bytes = float(stats.sizeInBytes()) if stats.sizeInBytes() is not None else -1.0
            row_opt = stats.rowCount()
            est_rows = float(row_opt.get()) if row_opt is not None and row_opt.isDefined() else -1.0
            return est_rows, est_bytes
    except Exception:
        pass
    return -1.0, -1.0


def unwrap_pre_execution_plan(executed_plan):
    """If root is AdaptiveSparkPlanExec (nodeName() == 'AdaptiveSparkPlan' in Spark 3.5), return inputPlan()."""
    try:
        name = str(executed_plan.nodeName())
        if name in {"AdaptiveSparkPlan", "AdaptiveSparkPlanExec"}:
            return executed_plan.inputPlan()
    except Exception:
        pass
    return executed_plan


def unwrap_final_execution_plan(executed_plan):
    """If root is AdaptiveSparkPlanExec, return finalPhysicalPlan() after execution."""
    try:
        name = str(executed_plan.nodeName())
        if name in {"AdaptiveSparkPlan", "AdaptiveSparkPlanExec"}:
            return executed_plan.finalPhysicalPlan()
    except Exception:
        pass
    return executed_plan


def parse_jvm_plan(
    plan_root,
    use_pre_exec: bool = True,
    jvm=None,
    extract_stats: bool = True,
) -> list[dict[str, Any]]:
    """Parse a PySpark JVM SparkPlan into a post-order list of node dicts.

    When `extract_stats=True` and `jvm` is provided (from `df.sparkSession._jvm`),
    temporarily sets `spark.sql.cbo.enabled=true` solely while reading
    `logicalLink().get().stats()` so `est_rows` is computed from Hive ANALYZE TABLE
    statistics without altering the physical plan. Restores the prior setting and
    clears visited logical-plan stats caches in a `finally:` block.
    Pass `extract_stats=False` when only `plan_id` is needed (e.g. re-apply checks
    or post-execution `final_plan_id`) to avoid redundant stats recomputation.
    """
    root = unwrap_pre_execution_plan(plan_root) if use_pre_exec else unwrap_final_execution_plan(plan_root)
    nodes: list[dict[str, Any]] = []
    visited_lps: list[Any] = []
    sql_conf = None
    old_cbo: str | None = None
    force_cbo = False
    if extract_stats and jvm is not None:
        try:
            sql_conf = jvm.org.apache.spark.sql.internal.SQLConf.get()
            old_cbo = str(sql_conf.getConfString("spark.sql.cbo.enabled"))
            if old_cbo.lower() != "true":
                sql_conf.setConfString("spark.sql.cbo.enabled", "true")
                force_cbo = True
        except Exception:
            sql_conf = None
            old_cbo = None
            force_cbo = False

    def _scala_seq_to_list(seq) -> list[Any]:
        if seq is None:
            return []
        try:
            it = seq.iterator()
            out = []
            while it.hasNext():
                out.append(it.next())
            return out
        except Exception:
            return []

    def _visit(jvm_node) -> int:
        child_indices: list[int] = []
        for child in _scala_seq_to_list(jvm_node.children()):
            child_indices.append(_visit(child))
        try:
            subq_seq = jvm_node.subqueries()
            for sq in _scala_seq_to_list(subq_seq):
                child_indices.append(_visit(sq))
        except Exception:
            pass

        op = str(jvm_node.nodeName())
        raw_text = str(jvm_node.simpleString(100))
        text = normalize_node_text(raw_text)
        if extract_stats:
            est_rows, est_bytes = _safe_stats(jvm_node, force_cbo=force_cbo, visited_lps=visited_lps)
        else:
            est_rows, est_bytes = -1.0, -1.0
        tables = _extract_tables_from_text(op, raw_text)
        idx = len(nodes)
        nodes.append(
            {
                "idx": idx,
                "op": op,
                "text": text,
                "children": child_indices,
                "est_rows": est_rows,
                "est_bytes": est_bytes,
                "tables": tables,
            }
        )
        return idx

    try:
        _visit(root)
    finally:
        if sql_conf is not None and old_cbo is not None and force_cbo:
            try:
                sql_conf.setConfString("spark.sql.cbo.enabled", old_cbo)
            except Exception:
                pass
            for lp in visited_lps:
                try:
                    lp.invalidateStatsCache()
                except Exception:
                    pass
    return nodes


def parse_spark_dataframe(
    df,
    use_pre_exec: bool = True,
    extract_stats: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Return (plan_id, nodes) for a PySpark DataFrame without executing it."""
    qe = df._jdf.queryExecution()
    executed = qe.executedPlan()
    jvm = None
    if extract_stats:
        try:
            jvm = df.sparkSession._jvm
        except Exception:
            pass
    nodes = parse_jvm_plan(executed, use_pre_exec=use_pre_exec, jvm=jvm, extract_stats=extract_stats)
    return plan_id_from_nodes(nodes), nodes


def build_resources_dict(
    hw_cfg: dict[str, Any],
    alloc_id: str,
    data_size_gb: float = 0.0,
    measured_hw: dict[str, float] | None = None,
) -> dict[str, float]:
    """Build the 12-key resources dict matching features.yaml:res_order."""
    alloc = hw_cfg["allocations"][alloc_id]
    storage = hw_cfg["storage"]
    network = hw_cfg["network"]
    total_cores = alloc["num_executors"] * alloc["cores_per_executor"]
    total_mem = alloc["num_executors"] * alloc["executor_memory_gb"]
    read_mbps = (measured_hw or {}).get("disk_read_mbps", storage["read_mbps"])
    write_mbps = (measured_hw or {}).get("disk_write_mbps", storage["write_mbps"])
    return {
        "num_executors": float(alloc["num_executors"]),
        "cores_per_executor": float(alloc["cores_per_executor"]),
        "executor_memory_gb": float(alloc["executor_memory_gb"]),
        "driver_memory_gb": float(hw_cfg["driver_memory_gb"]),
        "total_cores": float(total_cores),
        "total_executor_memory_gb": float(total_mem),
        "disk_read_mbps": float(read_mbps),
        "disk_write_mbps": float(write_mbps),
        "net_gbps": float(network["gbps"]),
        "storage_is_nvme": 1.0 if storage["tier"].lower() == "nvme" else 0.0,
        "shuffle_partitions": float(alloc["shuffle_partitions"]),
        "data_size_gb": float(data_size_gb),
    }


def build_plan_record(
    *,
    query_uid: str,
    dataset: str,
    sf: int,
    query_id: str,
    template_id: str,
    variant: int,
    plan_id: str,
    hintset_aliases: list[str],
    is_default: bool,
    hw_id: str,
    alloc_id: str,
    resources: dict[str, float],
    nodes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a plans.jsonl object matching DATA_AND_SCHEMAS.md §4."""
    return {
        "query_uid": query_uid,
        "dataset": dataset,
        "sf": sf,
        "query_id": query_id,
        "template_id": template_id,
        "variant": variant,
        "plan_id": plan_id,
        "hintset_aliases": sorted(hintset_aliases),
        "is_default": is_default,
        "hw_id": hw_id,
        "alloc_id": alloc_id,
        "resources": resources,
        "nodes": nodes,
    }
