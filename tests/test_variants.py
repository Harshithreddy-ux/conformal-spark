"""Unit tests for query literal perturbation (T1.4)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("make_variants", ROOT / "scripts" / "make_variants.py")
make_variants = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(make_variants)


def test_perturbs_numeric_and_date_in_where() -> None:
    sql = """
    SELECT l_orderkey, l_extendedprice
    FROM lineitem
    WHERE l_shipdate >= DATE '1995-03-15'
      AND l_quantity BETWEEN 10 AND 20
      AND l_comment = 'kept_string'
    """
    out = make_variants.perturb_sql(sql, seed=42)
    assert out is not None
    assert "kept_string" in out
    assert out != sql


def test_returns_none_when_no_perturbable_literal() -> None:
    sql = "SELECT COUNT(*) FROM nation WHERE n_name = 'INDIA'"
    assert make_variants.perturb_sql(sql, seed=42) is None


def test_integer_stays_integer_and_between_ordered() -> None:
    sql = "SELECT * FROM orders WHERE o_totalprice BETWEEN 100 AND 105"
    out = make_variants.perturb_sql(sql, seed=7)
    assert out is not None
    assert "BETWEEN" in out.upper()
    import re

    m = re.search(r"BETWEEN\s+(\d+)\s+AND\s+(\d+)", out, flags=re.IGNORECASE)
    assert m is not None, f"Expected integer BETWEEN bounds in: {out}"
    low, high = int(m.group(1)), int(m.group(2))
    assert low <= high
