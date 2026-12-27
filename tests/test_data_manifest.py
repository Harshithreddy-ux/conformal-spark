"""Data manifest verification tests (T1.3)."""
from __future__ import annotations

import csv
from pathlib import Path

import duckdb
import pytest

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "data" / "parquet" / "manifest.csv"
PARQUET_ROOT = Path(__file__).resolve().parent.parent / "data" / "parquet"


def _load_manifest() -> dict[tuple[str, int], dict[str, int]]:
    if not MANIFEST_PATH.exists():
        pytest.skip(f"Manifest not generated yet: {MANIFEST_PATH}")
    grouped: dict[tuple[str, int], dict[str, int]] = {}
    with open(MANIFEST_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["sf"]))
            grouped.setdefault(key, {})[row["table"]] = int(row["rows"])
    return grouped


def test_tpch_sf1_table_count_and_lineitem() -> None:
    m = _load_manifest()
    if ("tpch", 1) not in m:
        pytest.skip("TPC-H SF1 not generated yet")
    tables = m[("tpch", 1)]
    assert len(tables) == 8, f"Expected 8 TPC-H tables, got {len(tables)}"
    assert tables["lineitem"] == 6_001_215, f"Expected 6,001,215 lineitem rows, got {tables['lineitem']}"


def test_tpcds_sf1_table_count() -> None:
    m = _load_manifest()
    if ("tpcds", 1) not in m:
        pytest.skip("TPC-DS SF1 not generated yet")
    tables = m[("tpcds", 1)]
    assert len(tables) == 24, f"Expected 24 TPC-DS tables, got {len(tables)}"


def test_job_table_count_and_no_orphan_movie_id() -> None:
    m = _load_manifest()
    if ("job", 50) not in m:
        pytest.skip("JOB-50 not generated yet")
    tables = m[("job", 50)]
    assert len(tables) == 21, f"Expected 21 JOB tables, got {len(tables)}"
    con = duckdb.connect(":memory:")
    title_path = (PARQUET_ROOT / "job" / "sf50" / "title" / "part-0.parquet").as_posix()
    for tbl_dir in sorted((PARQUET_ROOT / "job" / "sf50").iterdir()):
        if not tbl_dir.is_dir() or tbl_dir.name == "title":
            continue
        p = (tbl_dir / "part-0.parquet").as_posix()
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{p}'").fetchall()]
        if "movie_id" in cols:
            orphans = con.execute(
                f"""
                SELECT COUNT(*) FROM '{p}' x
                LEFT JOIN '{title_path}' t ON x.movie_id = t.id
                WHERE x.movie_id IS NOT NULL AND t.id IS NULL
                """
            ).fetchone()[0]
            assert orphans == 0, f"JOB-50 table {tbl_dir.name} has {orphans} orphan movie_id rows"
    con.close()
