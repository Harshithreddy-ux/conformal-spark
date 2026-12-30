#!/usr/bin/env bash
set -euo pipefail

# Keep all containers started and used within one WSL session so Docker Desktop WSL integration stays active.
echo "=== Starting S1_dev Spark + bd04-driver ==="
docker start bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 bd04-driver
sleep 6
docker ps --format 'table {{.Names}}\t{{.Status}}'

# Run as root inside bd04-driver so /mnt/c bind-mounted data/spark-events allows chmod.
docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/workspace/src:/opt/spark/python:$PY4J
  export SPARK_HOME=/opt/spark
  export PATH=$SPARK_HOME/bin:$PATH
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077

  echo "=== Checking tpch_sf1 in Hive catalog ==="
  python3 -c "
from bd04.common import config
from bd04.common.spark_session import create_spark_session
hw = config.load(\"configs/hw_source.yaml\", kind=\"hw\")
spark = create_spark_session(hw, \"S1_dev\", app_name=\"bd04-check-db\")
spark.sparkContext.setLogLevel(\"ERROR\")
dbs = [r.namespace for r in spark.sql(\"SHOW DATABASES\").collect()]
print(\"Databases:\", dbs)
tbls = [r.tableName for r in spark.sql(\"SHOW TABLES IN tpch_sf1\").collect()]
print(\"tpch_sf1 tables:\", len(tbls), tbls)
desc = spark.sql(\"DESCRIBE EXTENDED tpch_sf1.lineitem\").collect()
print(\"lineitem Stats:\", [r.data_type for r in desc if r.col_name == \"Statistics\"])
spark.stop()
"

  echo "=== Running 5-query pilot (q1,q3,q5,q6,q10, v0) on S1_dev (timeout_s=300) ==="
  rm -f data/processed/plans.jsonl data/processed/runs.parquet
  T0=$(date +%s)
  python3 -m bd04.plan_extractor \
    --dataset tpch --sf 1 --hw configs/hw_source.yaml --alloc S1_dev \
    --queries q1,q3,q5,q6,q10 --variant 0 --timeout-s 300
  T1=$(date +%s)
  ELAPSED=$((T1 - T0))
  echo "=== Pilot S1_dev wall-clock elapsed: ${ELAPSED}s ==="

  python3 -c "
import json, pandas as pd
from bd04.plan_extractor.labels import summarize_missing_stats
plans = [json.loads(line) for line in open(\"data/processed/plans.jsonl\")]
print(\"Pilot plans:\", len(plans), \"missing stats:\", summarize_missing_stats(plans))
runs = pd.read_parquet(\"data/processed/runs.parquet\")
print(\"Pilot runs:\", len(runs), \"status:\", runs[\"status\"].value_counts().to_dict())
print(\"Pilot total measured latency_s:\", round(float(runs[\"latency_s\"].sum()), 2))
print(\"Pilot median latency_s:\", round(float(runs[\"latency_s\"].median()), 3))
el = $ELAPSED
per_q = el / 5.0
est_s1_h = (per_q * 110) / 3600.0
est_total_h = est_s1_h * 2.3
print(f\"Linear S1_dev (110 queries): {est_s1_h:.2f} h ({per_q:.1f} s/query)\")
print(f\"Conservative total (S1_dev + T1_dev, 2.3x): {est_total_h:.2f} h\")
"
'
