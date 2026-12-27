"""Convert JOB IMDB CSV dump to Parquet at sf=100 (full) and sf=50 (movie-key sampled).

Sampling rule (DATA_AND_SCHEMAS.md §1, deviation D2):
  - 50 = keep movies with crc32(CAST(title.id AS VARCHAR)) % 2 == 0
  - Semi-join every table with `movie_id` to kept `title.id`.
  - Semi-join `movie_link.linked_movie_id` to kept `title.id` too.
  - `person_info`, `name`, `aka_name`, `company_name`, `keyword`, and type tables stay whole.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import duckdb

MANIFEST_PATH = Path("data/parquet/manifest.csv")
MANIFEST_HEADER = ["dataset", "sf", "table", "rows", "bytes"]

WHOLE_TABLES = {
    "person_info",
    "name",
    "aka_name",
    "company_name",
    "keyword",
    "kind_type",
    "info_type",
    "comp_cast_type",
    "company_type",
    "link_type",
    "role_type",
}


def parse_schema_sql(schema_path: Path) -> dict[str, list[tuple[str, str]]]:
    """Parse JOB schema.sql into {table_name: [(col_name, duckdb_type), ...]}."""
    text = schema_path.read_text(encoding="utf-8")
    tables: dict[str, list[tuple[str, str]]] = {}
    for m in re.finditer(r"CREATE\s+TABLE\s+(\w+)\s*\((.*?)\)\s*;", text, flags=re.IGNORECASE | re.DOTALL):
        tbl = m.group(1).lower()
        body = m.group(2)
        cols: list[tuple[str, str]] = []
        for raw_line in body.split(","):
            line = raw_line.strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith(("PRIMARY KEY", "FOREIGN KEY", "UNIQUE", "CONSTRAINT")):
                continue
            parts = line.split()
            col_name = parts[0].strip('"').lower()
            raw_type = parts[1].lower()
            if raw_type.startswith(("integer", "int")):
                duck_type = "INTEGER"
            elif raw_type.startswith("bigint"):
                duck_type = "BIGINT"
            elif raw_type.startswith(("varchar", "character", "text", "char")):
                duck_type = "VARCHAR"
            else:
                duck_type = "VARCHAR"
            cols.append((col_name, duck_type))
        tables[tbl] = cols
    return tables


def update_manifest(rows_to_add: list[dict[str, object]], manifest_path: Path = MANIFEST_PATH) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[tuple[str, str, str], dict[str, object]] = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing[(row["dataset"], str(row["sf"]), row["table"])] = row
    for row in rows_to_add:
        existing[(str(row["dataset"]), str(row["sf"]), str(row["table"]))] = row
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        for k in sorted(existing.keys()):
            writer.writerow(existing[k])


def build_job_parquet(raw_dir: Path, out_dir: Path, fractions: list[int], manifest_path: Path = MANIFEST_PATH) -> None:
    schema_path = raw_dir / "schema.sql"
    if not schema_path.exists():
        raise FileNotFoundError(f"JOB schema.sql not found at {schema_path}. Run scripts/get_job.sh first.")
    schema = parse_schema_sql(schema_path)
    con = duckdb.connect(":memory:")
    manifest_rows: list[dict[str, object]] = []

    # Load all 21 CSVs into DuckDB with explicit schema
    for tbl, cols in sorted(schema.items()):
        csv_path = raw_dir / f"{tbl}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing JOB CSV file: {csv_path}")
        col_struct = ", ".join(f"'{c}': '{t}'" for c, t in cols)
        con.execute(
            f"""
            CREATE TABLE {tbl} AS
            SELECT * FROM read_csv(
                '{csv_path.as_posix()}',
                header=false,
                delim=',',
                quote='"',
                escape='\\',
                nullstr='',
                columns={{{col_struct}}}
            );
            """
        )

    for frac in fractions:
        if frac not in {50, 100}:
            raise ValueError(f"JOB fraction must be 50 or 100, got {frac}")
        if frac == 50:
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE _kept_movies AS
                SELECT id FROM title WHERE (crc32(CAST(id AS VARCHAR)) % 2) = 0;
                """
            )
        for tbl, cols in sorted(schema.items()):
            col_names = {c for c, _ in cols}
            tbl_dir = out_dir / f"sf{frac}" / tbl
            tbl_dir.mkdir(parents=True, exist_ok=True)
            out_file = tbl_dir / "part-0.parquet"

            if frac == 100 or tbl in WHOLE_TABLES:
                sql = f"SELECT * FROM {tbl}"
            elif tbl == "title":
                sql = "SELECT t.* FROM title t INNER JOIN _kept_movies k ON t.id = k.id"
            elif tbl == "movie_link":
                sql = (
                    "SELECT ml.* FROM movie_link ml "
                    "INNER JOIN _kept_movies k1 ON ml.movie_id = k1.id "
                    "INNER JOIN _kept_movies k2 ON ml.linked_movie_id = k2.id"
                )
            elif "movie_id" in col_names:
                sql = f"SELECT x.* FROM {tbl} x INNER JOIN _kept_movies k ON x.movie_id = k.id"
            else:
                sql = f"SELECT * FROM {tbl}"

            con.execute(
                f"COPY ({sql}) TO '{out_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);"
            )
            row_count = int(con.execute(f"SELECT COUNT(*) FROM ({sql});").fetchone()[0])
            byte_size = out_file.stat().st_size
            manifest_rows.append(
                {"dataset": "job", "sf": frac, "table": tbl, "rows": row_count, "bytes": byte_size}
            )
            print(f"  job sf{frac} {tbl}: {row_count:,} rows ({byte_size / 1e6:.2f} MB)")

    con.close()
    update_manifest(manifest_rows, manifest_path=manifest_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sample and convert JOB IMDB CSVs to Parquet")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/imdb"))
    parser.add_argument("--fraction", type=int, nargs="+", default=[100, 50])
    parser.add_argument("--out", type=Path, default=Path("data/parquet/job"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)
    build_job_parquet(args.raw_dir, args.out, args.fraction, args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
