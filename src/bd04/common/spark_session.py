"""SparkSession builder and smoke test for BD-04.

Follows ENV_AND_HW_SETUP.md §1 and §5. Uses Spark 3.5.3 with persistent Hive catalog
and no dynamic allocation.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from bd04.common import config


def build_spark_conf(
    hw_cfg: dict[str, Any],
    alloc_id: str,
    app_name: str = "bd04",
    master_url: str | None = None,
    warehouse_dir: str | Path = "data/spark-warehouse",
    event_log_dir: str | Path = "data/spark-events",
) -> dict[str, str]:
    """Build the Spark configuration dictionary for a given hw config and allocation."""
    allocs = hw_cfg["allocations"]
    if alloc_id not in allocs:
        raise config.ConfigError(f"Allocation '{alloc_id}' not in {sorted(allocs)}")
    alloc = allocs[alloc_id]
    master = master_url or os.environ.get("SPARK_MASTER_URL", "spark://spark-master:7077")
    total_cores = alloc["num_executors"] * alloc["cores_per_executor"]

    return {
        "spark.app.name": f"{app_name}-{hw_cfg['hw_id']}-{alloc_id}",
        "spark.master": master,
        "spark.sql.adaptive.enabled": "true",
        "spark.dynamicAllocation.enabled": "false",
        "spark.sql.shuffle.partitions": str(alloc["shuffle_partitions"]),
        "spark.driver.memory": f"{hw_cfg['driver_memory_gb']}g",
        "spark.executor.instances": str(alloc["num_executors"]),
        "spark.executor.cores": str(alloc["cores_per_executor"]),
        "spark.cores.max": str(total_cores),
        "spark.executor.memory": f"{alloc['executor_memory_gb']}g",
        "spark.executor.memoryOverhead": "1g",
        "spark.serializer": "org.apache.spark.serializer.KryoSerializer",
        "spark.eventLog.enabled": "true",
        "spark.eventLog.dir": str(Path(event_log_dir).resolve()),
        "spark.sql.catalogImplementation": "hive",
        "spark.sql.warehouse.dir": str(Path(warehouse_dir).resolve()),
        "spark.sql.execution.arrow.pyspark.enabled": "false",
    }


def create_spark_session(
    hw_cfg: dict[str, Any],
    alloc_id: str,
    app_name: str = "bd04",
    master_url: str | None = None,
    warehouse_dir: str | Path = "data/spark-warehouse",
    event_log_dir: str | Path = "data/spark-events",
):
    """Create a real PySpark SparkSession configured for BD-04."""
    from pyspark.sql import SparkSession

    Path(warehouse_dir).mkdir(parents=True, exist_ok=True)
    Path(event_log_dir).mkdir(parents=True, exist_ok=True)

    conf_map = build_spark_conf(
        hw_cfg=hw_cfg,
        alloc_id=alloc_id,
        app_name=app_name,
        master_url=master_url,
        warehouse_dir=warehouse_dir,
        event_log_dir=event_log_dir,
    )
    builder = SparkSession.builder
    for k, v in conf_map.items():
        builder = builder.config(k, v)
    spark = builder.enableHiveSupport().getOrCreate()
    return spark


def run_smoke_test(hw_path: str, alloc_id: str | None = None) -> int:
    hw_cfg = config.load(hw_path, kind="hw")
    resolved_alloc = alloc_id or hw_cfg["primary_alloc"]
    alloc = hw_cfg["allocations"][resolved_alloc]
    spark = create_spark_session(hw_cfg, resolved_alloc, app_name="bd04-smoke")
    try:
        version = spark.version
        sc = spark.sparkContext
        exec_infos = sc._jsc.sc().statusTracker().getExecutorInfos()
        # Exclude the driver entry
        workers = [e for e in exec_infos if e.host() != sc._conf.get("spark.driver.host", "") or e.totalCores() > 0]
        # More reliable: subtract 1 if driver is listed
        worker_infos = list(exec_infos)
        non_driver = [e for e in worker_infos if "driver" not in str(e.host()).lower()]
        num_executors = max(len(non_driver) - 1, 0) if len(non_driver) > alloc["num_executors"] else len(non_driver)
        print(f"Spark version: {version}")
        print(f"hw_id={hw_cfg['hw_id']} alloc_id={resolved_alloc} run_mode={hw_cfg['run_mode']}")
        print(
            f"Configured: {alloc['num_executors']} executors, "
            f"{alloc['cores_per_executor']} cores each, "
            f"{alloc['executor_memory_gb']}g memory each"
        )
        print(f"Observed executor entries (incl. driver): {len(worker_infos)}")
        assert version == "3.5.3", f"Expected Spark 3.5.3, got {version}"
        # Trigger a tiny real action (no Python UDF)
        cnt = spark.range(100).count()
        print(f"Smoke action count={cnt} OK")
    finally:
        spark.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BD-04 SparkSession smoke test")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test")
    parser.add_argument("--hw", required=True, help="Path to hw_*.yaml")
    parser.add_argument("--alloc", help="Allocation ID")
    args = parser.parse_args(argv)
    if args.smoke:
        return run_smoke_test(args.hw, args.alloc)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
