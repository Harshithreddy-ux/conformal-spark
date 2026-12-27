"""Generate literal-perturbed query variants (DATA_AND_SCHEMAS.md §2, deviation D3).

- v0 = original text.
- TPC-H: v1..v4 (variants: 5), TPC-DS: v1 (variants: 2), JOB: none (variants: 1).
- Perturbs only literals in comparisons in WHERE:
  - dates shift uniform ±180 days
  - numbers × U(0.8, 1.2), integers stay integers
  - BETWEEN keeps low <= high
  - strings unchanged
- Seed = sha1(global_seed, query_id, variant).
- Variants with no perturbable literal are not created.
"""
from __future__ import annotations

import argparse
import random
import re
from datetime import date, timedelta
from pathlib import Path

import sqlglot
from sqlglot import exp

from bd04.common import config
from bd04.common.seed import derive_seed

DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def _shift_date(text: str, rng: random.Random, max_days: int) -> str | None:
    m = DATE_RE.match(text.strip())
    if not m:
        return None
    try:
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    delta = rng.randint(-max_days, max_days)
    if delta == 0:
        delta = 1
    return (d + timedelta(days=delta)).isoformat()


def _perturb_literal(node: exp.Expression, rng: random.Random, date_shift_days: int, num_lo: float, num_hi: float) -> bool:
    """Mutate a single literal node in place if perturbable. Return True if changed."""
    if isinstance(node, exp.Literal):
        if node.is_number:
            raw = node.this
            if "." in raw or "e" in raw.lower():
                val = float(raw)
                new_val = round(val * rng.uniform(num_lo, num_hi), 4)
                node.set("this", str(new_val))
            else:
                val = int(raw)
                if val == 0:
                    return False
                new_val = int(round(val * rng.uniform(num_lo, num_hi)))
                node.set("this", str(new_val))
            return True
        if node.is_string:
            shifted = _shift_date(node.this, rng, date_shift_days)
            if shifted is not None:
                node.set("this", shifted)
                return True
            return False
    if isinstance(node, exp.Cast) and isinstance(node.this, exp.Literal) and node.this.is_string:
        if node.to and node.to.is_type("DATE"):
            shifted = _shift_date(node.this.this, rng, date_shift_days)
            if shifted is not None:
                node.this.set("this", shifted)
                return True
    return False


def _is_date_literal(node: exp.Expression) -> bool:
    if isinstance(node, exp.Literal) and node.is_string and DATE_RE.match(node.this.strip()):
        return True
    if isinstance(node, exp.Cast) and isinstance(node.this, exp.Literal) and node.this.is_string:
        if node.to and node.to.is_type("DATE"):
            return True
    return False


def _extract_comparable_value(node: exp.Expression):
    if isinstance(node, exp.Literal) and node.is_number:
        return float(node.this)
    if isinstance(node, exp.Literal) and node.is_string and DATE_RE.match(node.this.strip()):
        return date.fromisoformat(node.this.strip())
    if isinstance(node, exp.Cast) and isinstance(node.this, exp.Literal) and node.this.is_string:
        if DATE_RE.match(node.this.this.strip()):
            return date.fromisoformat(node.this.this.strip())
    return None


def _swap_literal_values(low_node: exp.Expression, high_node: exp.Expression) -> None:
    low_lit = low_node.this if isinstance(low_node, exp.Cast) else low_node
    high_lit = high_node.this if isinstance(high_node, exp.Cast) else high_node
    if isinstance(low_lit, exp.Literal) and isinstance(high_lit, exp.Literal):
        tmp = low_lit.this
        low_lit.set("this", high_lit.this)
        high_lit.set("this", tmp)


def perturb_sql(
    sql: str,
    seed: int,
    date_shift_days: int = 180,
    numeric_low: float = 0.8,
    numeric_high: float = 1.2,
    dialect: str = "spark",
) -> str | None:
    """Return perturbed SQL string, or None if no perturbable literal exists in WHERE comparisons."""
    parsed = sqlglot.parse_one(sql, read=dialect)
    rng = random.Random(seed)
    changed = False

    for where in parsed.find_all(exp.Where):
        # Handle BETWEEN first so low <= high is enforced
        visited_ids: set[int] = set()
        for between in where.find_all(exp.Between):
            low = between.args.get("low")
            high = between.args.get("high")
            if low is not None and high is not None:
                c_low = _perturb_literal(low, rng, date_shift_days, numeric_low, numeric_high)
                c_high = _perturb_literal(high, rng, date_shift_days, numeric_low, numeric_high)
                if c_low or c_high:
                    changed = True
                    v_low = _extract_comparable_value(low)
                    v_high = _extract_comparable_value(high)
                    if v_low is not None and v_high is not None and type(v_low) is type(v_high) and v_low > v_high:
                        _swap_literal_values(low, high)
                visited_ids.add(id(low))
                visited_ids.add(id(high))

        for cmp_node in where.find_all((exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
            for side in (cmp_node.left, cmp_node.right):
                if side is None or id(side) in visited_ids:
                    continue
                if isinstance(side, exp.Literal) or _is_date_literal(side):
                    if _perturb_literal(side, rng, date_shift_days, numeric_low, numeric_high):
                        changed = True
                        visited_ids.add(id(side))

    if not changed:
        return None
    return parsed.sql(dialect=dialect, pretty=True)


def generate_variants(
    workloads_path: str = "configs/workloads.yaml",
    experiments_path: str = "configs/experiments.yaml",
) -> None:
    wl = config.load(workloads_path)
    ex = config.load(experiments_path)
    global_seed = ex["seed"]
    p = wl["perturb"]

    for ds_name, ds_cfg in wl["datasets"].items():
        n_variants = ds_cfg["variants"]
        if n_variants <= 1:
            print(f"{ds_name}: variants={n_variants}, skipping perturbation.")
            continue
        qdir = Path(ds_cfg["query_dir"])
        if not qdir.exists():
            print(f"{ds_name}: query dir {qdir} does not exist yet; skipping.")
            continue
        created = 0
        for v0_path in sorted(qdir.glob("*-v0.sql")):
            query_id = v0_path.name[: -len("-v0.sql")]
            sql_text = v0_path.read_text(encoding="utf-8")
            for v in range(1, n_variants):
                seed = derive_seed(global_seed, query_id, v)
                new_sql = perturb_sql(
                    sql_text,
                    seed=seed,
                    date_shift_days=p["date_shift_days"],
                    numeric_low=p["numeric_low"],
                    numeric_high=p["numeric_high"],
                )
                out_path = qdir / f"{query_id}-v{v}.sql"
                if new_sql is not None:
                    out_path.write_text(new_sql + "\n", encoding="utf-8")
                    created += 1
        print(f"{ds_name}: created {created} perturbed variant file(s).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create literal-perturbed SQL variants")
    parser.add_argument("--workloads", default="configs/workloads.yaml")
    parser.add_argument("--experiments", default="configs/experiments.yaml")
    args = parser.parse_args(argv)
    generate_variants(args.workloads, args.experiments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
