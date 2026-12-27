"""Create external Hive tables in Spark catalog and run ANALYZE TABLE ... FOR ALL COLUMNS."""
from __future__ import annotations

import argparse
from pathlib import Path

from bd04.common import config
from bd04.common.spark_session import create_spark_session


def load_dataset(spark, dataset: str, sf: int, parquet_root: Path) -> None:
    db_name = f"{dataset}_sf{sf}"
    ds_dir = parquet_root / dataset / f"sf{sf}"
    if not ds_dir.exists():
        raise FileNotFoundError(f"Parquet directory missing: {ds_dir}")

    spark.sql(f"CREATE DATABASE IF NOT EXISTS {db_name}")
    spark.sql(f"USE {db_name}")
    table_dirs = sorted(p for p in ds_dir.iterdir() if p.is_dir())
    if not table_dirs:
        raise ValueError(f"No table directories found in {ds_dir}")

    for tbl_dir in table_dirs:
        tbl = tbl_dir.name
        loc = tbl_dir.resolve().as_posix()
        spark.sql(f"DROP TABLE IF EXISTS {db_name}.{tbl}")
        spark.sql(f"CREATE TABLE {db_name}.{tbl} USING PARQUET LOCATION '{loc}'")
        spark.sql(f"ANALYZE TABLE {db_name}.{tbl} COMPUTE STATISTICS FOR ALL COLUMNS")
        print(f"Loaded and analyzed {db_name}.{tbl}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load Parquet tables into persistent Spark Hive catalog")
    parser.add_argument("--all", action="store_true", help="Load all datasets/sfs from workloads.yaml")
    parser.add_argument("--dataset", choices=["tpch", "tpcds", "job"])
    parser.add_argument("--sf", type=int)
    parser.add_argument("--hw", default="configs/hw_source.yaml")
    parser.add_argument("--alloc", default=None)
    parser.add_argument("--parquet-root", type=Path, default=Path("data/parquet"))
    args = parser.parse_args(argv)

    hw_cfg = config.load(args.hw, kind="hw")
    alloc_id = args.alloc or hw_cfg["primary_alloc"]
    workloads = config.load("configs/workloads.yaml")

    spark = create_spark_session(hw_cfg, alloc_id, app_name="bd04-load-tables")
    try:
        if args.all:
            for ds_name, ds_cfg in workloads["datasets"].items():
                for sf in ds_cfg["sfs"]:
                    ds_dir = args.parquet_root / ds_name / f"sf{sf}"
                    if ds_dir.exists():
                        load_dataset(spark, ds_name, sf, args.parquet_root)
                    else:
                        print(f"Skipping {ds_name} sf{sf} (not generated yet at {ds_dir})")
        else:
            if not args.dataset or not args.sf:
                parser.error("Provide --all or both --dataset and --sf")
            load_dataset(spark, args.dataset, args.sf, args.parquet_root)
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
