"""Generate authentic TPC-H-spec substitution variants v1..v4 for the 7 templates
that make_variants.py leaves at v0 (q1, q9, q11, q13, q16, q17, q21).

See docs/deviations.md item R21 (NOT APPROVED). Uses deterministic seeded selection
from standard TPC-H qgen parameter domains. Never modifies existing v0..v4 files
unless --overwrite is passed.
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import sqlglot

from bd04.common import config
from bd04.common.seed import derive_seed

TPCH_NATIONS = [
    "ALGERIA", "ARGENTINA", "BRAZIL", "CANADA", "EGYPT", "ETHIOPIA", "FRANCE",
    "GERMANY", "INDIA", "INDONESIA", "IRAN", "IRAQ", "JAPAN", "JORDAN", "KENYA",
    "MOROCCO", "MOZAMBIQUE", "PERU", "CHINA", "ROMANIA", "SAUDI ARABIA", "VIETNAM",
    "RUSSIA", "UNITED KINGDOM", "UNITED STATES",
]
TPCH_COLORS = ["blue", "red", "yellow", "orange", "brown", "purple", "pink", "magenta", "coral", "plum"]
TPCH_Q13_PAIRS = [
    ("pending", "packages"),
    ("unusual", "accounts"),
    ("express", "deposits"),
    ("special", "packages"),
    ("unusual", "packages"),
    ("express", "requests"),
]
TPCH_Q17_SPECS = [
    ("Brand#13", "SM BOX"),
    ("Brand#34", "LG CASE"),
    ("Brand#42", "MED BAG"),
    ("Brand#51", "WRAP PKG"),
    ("Brand#25", "SM PKG"),
]


def build_variant(query_id: str, sql_text: str, variant: int, global_seed: int) -> str | None:
    seed = derive_seed(global_seed, query_id, f"tpch-sub-{variant}")
    rng = random.Random(seed)
    idx = variant - 1

    if query_id == "q1":
        # TPC-H Q1: DELTA in [60, 120] days
        deltas = [65, 78, 102, 115]
        delta = deltas[idx]
        new_sql, n = re.subn(r"interval\s+'90'\s+day", f"interval '{delta}' day", sql_text, flags=re.IGNORECASE)
        return new_sql if n == 1 else None

    if query_id == "q9":
        color = TPCH_COLORS[idx]
        new_sql, n = re.subn(r"'%green%'", f"'%{color}%'", sql_text, flags=re.IGNORECASE)
        return new_sql if n == 1 else None

    if query_id == "q11":
        choices = [n for n in ("FRANCE", "JAPAN", "INDIA", "BRAZIL", "CANADA", "CHINA") if n != "GERMANY"]
        nation = choices[idx]
        frac = round(0.0001 * rng.uniform(0.8, 1.2), 10)
        new_sql, n_nat = re.subn(r"'GERMANY'", f"'{nation}'", sql_text)
        new_sql, n_frac = re.subn(r"0\.0001000000", f"{frac:.10f}", new_sql)
        return new_sql if (n_nat == 2 and n_frac == 1) else None

    if query_id == "q13":
        w1, w2 = TPCH_Q13_PAIRS[idx]
        new_sql, n = re.subn(r"'%special%requests%'", f"'%{w1}%{w2}%'", sql_text, flags=re.IGNORECASE)
        return new_sql if n == 1 else None

    if query_id == "q16":
        sizes = sorted(rng.sample(range(1, 51), 8))
        brands = ["Brand#12", "Brand#23", "Brand#34", "Brand#52"]
        size_str = ", ".join(str(s) for s in sizes)
        new_sql, n_sz = re.subn(r"p_size\s+in\s*\([^)]+\)", f"p_size in ({size_str})", sql_text, flags=re.IGNORECASE)
        new_sql, n_br = re.subn(r"p_brand\s*<>\s*'Brand#45'", f"p_brand <> '{brands[idx]}'", new_sql, flags=re.IGNORECASE)
        return new_sql if (n_sz == 1 and n_br == 1) else None

    if query_id == "q17":
        brand, container = TPCH_Q17_SPECS[idx]
        new_sql, n_br = re.subn(r"'Brand#23'", f"'{brand}'", sql_text)
        new_sql, n_ct = re.subn(r"'MED BOX'", f"'{container}'", new_sql)
        return new_sql if (n_br == 1 and n_ct == 1) else None

    if query_id == "q21":
        choices = [n for n in ("JAPAN", "FRANCE", "BRAZIL", "INDIA", "GERMANY", "CHINA") if n != "SAUDI ARABIA"]
        nation = choices[idx]
        new_sql, n = re.subn(r"'SAUDI ARABIA'", f"'{nation}'", sql_text)
        return new_sql if n == 1 else None

    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Add TPC-H substitution variants v1..v4 for remaining 7 templates")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    ex = config.load("configs/experiments.yaml")
    wl = config.load("configs/workloads.yaml")
    global_seed = int(ex["seed"])
    qdir = Path(wl["datasets"]["tpch"]["query_dir"])

    created = 0
    for qid in ("q1", "q9", "q11", "q13", "q16", "q17", "q21"):
        v0_path = qdir / f"{qid}-v0.sql"
        sql_text = v0_path.read_text(encoding="utf-8")
        for v in range(1, 5):
            out_path = qdir / f"{qid}-v{v}.sql"
            if out_path.exists() and not args.overwrite:
                continue
            new_sql = build_variant(qid, sql_text, v, global_seed)
            if new_sql is None:
                raise RuntimeError(f"Failed to build substitution variant {qid}-v{v}")
            # Validate SQL syntax with sqlglot spark dialect
            sqlglot.parse_one(new_sql, read="spark")
            out_path.write_text(new_sql, encoding="utf-8")
            created += 1
            print(f"Created {out_path.name}")

    total = len(list(qdir.glob("*-v*.sql")))
    print(f"Done: created {created} variant(s); total TPC-H SQL files = {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
