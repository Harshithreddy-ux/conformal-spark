"""Generate TPC-H or TPC-DS Parquet datasets using DuckDB (D1 in docs/deviations.md).

Writes tables to <out>/sf<sf>/<table>/part-0.parquet and updates data/parquet/manifest.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import duckdb

MANIFEST_PATH = Path("data/parquet/manifest.csv")
MANIFEST_HEADER = ["dataset", "sf", "table", "rows", "bytes"]


def update_manifest(rows_to_add: list[dict[str, object]], manifest_path: Path = MANIFEST_PATH) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[tuple[str, str, str], dict[str, object]] = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["dataset"], str(row["sf"]), row["table"])
                existing[key] = row
    for row in rows_to_add:
        key = (str(row["dataset"]), str(row["sf"]), str(row["table"]))
        existing[key] = row
    ordered = [existing[k] for k in sorted(existing.keys())]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        writer.writerows(ordered)


def generate_tpc(bench: str, sfs: list[int], out_dir: Path, manifest_path: Path = MANIFEST_PATH) -> None:
    if bench not in {"tpch", "tpcds"}:
        raise ValueError(f"bench must be 'tpch' or 'tpcds', got {bench!r}")
    ext_fn = "dbgen" if bench == "tpch" else "dsdgen"
    manifest_rows: list[dict[str, object]] = []

    for sf in sfs:
        print(f"Generating {bench} SF{sf} with DuckDB {ext_fn}...")
        con = duckdb.connect(":memory:")
        con.execute(f"INSTALL {bench};")
        con.execute(f"LOAD {bench};")
        con.execute(f"CALL {ext_fn}(sf={sf});")

        tables = [r[0] for r in con.execute("SHOW TABLES;").fetchall()]
        tables.sort()
        print(f"  Found {len(tables)} tables for {bench} SF{sf}")

        for tbl in tables:
            tbl_dir = out_dir / f"sf{sf}" / tbl
            tbl_dir.mkdir(parents=True, exist_ok=True)
            out_file = tbl_dir / "part-0.parquet"
            con.execute(
                f"COPY {tbl} TO '{out_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);"
            )
            row_count = int(con.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0])
            byte_size = out_file.stat().st_size
            manifest_rows.append(
                {
                    "dataset": bench,
                    "sf": sf,
                    "table": tbl,
                    "rows": row_count,
                    "bytes": byte_size,
                }
            )
            print(f"    {tbl}: {row_count:,} rows ({byte_size / 1e6:.2f} MB)")
        con.close()

    update_manifest(manifest_rows, manifest_path=manifest_path)
    print(f"Updated manifest: {manifest_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate TPC-H / TPC-DS Parquet via DuckDB")
    parser.add_argument("--bench", choices=["tpch", "tpcds"], required=True)
    parser.add_argument("--sf", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)
    generate_tpc(args.bench, args.sf, args.out, args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
