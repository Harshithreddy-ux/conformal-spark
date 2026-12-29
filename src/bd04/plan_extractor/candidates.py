"""Candidate plan generation via Spark hint sets and confs (ARCHITECTURE.md §1.1)."""
from __future__ import annotations

import time
from typing import Any

import sqlglot
from sqlglot import exp

from bd04.plan_extractor.parse import build_plan_record, parse_spark_dataframe


def _relation_aliases_for_select(select_node: exp.Select) -> list[str]:
    """Collect table aliases (or names if unaliased) directly in this SELECT's FROM/JOIN clauses."""
    aliases: list[str] = []
    from_clause = select_node.args.get("from")
    if from_clause is not None and isinstance(from_clause.this, exp.Table):
        aliases.append(from_clause.this.alias_or_name)
    for join in select_node.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            aliases.append(join.this.alias_or_name)
        elif isinstance(join.this, exp.Subquery) and join.this.alias:
            aliases.append(join.this.alias)
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for a in aliases:
        if a and a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq


def inject_join_hint(sql: str, hint: str | None, dialect: str = "spark") -> str:
    """Inject /*+ HINT(a,b,c) */ into every SELECT that has a join (ARCHITECTURE.md §1.1)."""
    if not hint:
        return sql
    parsed = sqlglot.parse_one(sql, read=dialect)
    for select_node in parsed.find_all(exp.Select):
        joins = select_node.args.get("joins") or []
        if not joins:
            continue
        aliases = _relation_aliases_for_select(select_node)
        if not aliases:
            continue
        hint_expr = exp.JoinHint(this=hint.upper(), expressions=[exp.to_identifier(a) for a in aliases])
        existing = select_node.args.get("hint")
        if existing is None:
            select_node.set("hint", exp.Hint(expressions=[hint_expr]))
        else:
            existing.expressions.append(hint_expr)
    return parsed.sql(dialect=dialect)


def generate_candidates_for_query(
    spark,
    *,
    sql: str,
    hintsets_cfg: dict[str, Any],
    query_uid: str,
    dataset: str,
    sf: int,
    query_id: str,
    template_id: str,
    variant: int,
    hw_id: str,
    alloc_id: str,
    resources: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, str], float]:
    """Plan a query under every hint set using fresh spark.newSession() instances.

    Returns:
      - deduplicated list of plan records (DATA_AND_SCHEMAS.md §4)
      - mapping plan_id -> primary hintset_name (for re-applying)
      - total planning time in ms
    """
    common_conf = hintsets_cfg["common"]
    hintsets = hintsets_cfg["hintsets"]
    by_plan_id: dict[str, dict[str, Any]] = {}
    primary_hintset: dict[str, str] = {}
    total_planning_ms = 0.0

    db_name = f"{dataset}_sf{sf}"
    for hs_name, hs_spec in hintsets.items():
        sess = spark.newSession()
        for k, v in common_conf.items():
            sess.conf.set(k, str(v))
        for k, v in hs_spec["conf"].items():
            sess.conf.set(k, str(v))
        sess.sql(f"USE {db_name}")
        hinted_sql = inject_join_hint(sql, hs_spec["hint"])

        t0 = time.perf_counter()
        df = sess.sql(hinted_sql)
        plan_id, nodes = parse_spark_dataframe(df, use_pre_exec=True)
        total_planning_ms += (time.perf_counter() - t0) * 1000.0

        is_def = hs_name == "H0_default"
        if plan_id in by_plan_id:
            rec = by_plan_id[plan_id]
            if hs_name not in rec["hintset_aliases"]:
                rec["hintset_aliases"].append(hs_name)
                rec["hintset_aliases"].sort()
            # Keep the node stats list with fewer missing est_rows without changing primary_hintset
            old_miss = sum(1 for n in rec["nodes"] if float(n.get("est_rows", -1.0)) < 0)
            new_miss = sum(1 for n in nodes if float(n.get("est_rows", -1.0)) < 0)
            if new_miss < old_miss:
                rec["nodes"] = nodes
            if is_def:
                rec["is_default"] = True
                primary_hintset[plan_id] = hs_name
        else:
            by_plan_id[plan_id] = build_plan_record(
                query_uid=query_uid,
                dataset=dataset,
                sf=sf,
                query_id=query_id,
                template_id=template_id,
                variant=variant,
                plan_id=plan_id,
                hintset_aliases=[hs_name],
                is_default=is_def,
                hw_id=hw_id,
                alloc_id=alloc_id,
                resources=resources,
                nodes=nodes,
            )
            primary_hintset[plan_id] = hs_name

    return list(by_plan_id.values()), primary_hintset, total_planning_ms
