#!/usr/bin/env bash
set -euo pipefail

REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
cd "$REPO"
mkdir -p data/spark-events data/spark-warehouse data/parquet data/processed/archive_pilot_v2

# Preserve pre-b0a5ec1 pilot files without deleting anything
for f in plans.jsonl runs.parquet exp4_pilot_smoke.csv exp4_pilot_smoke.meta.json; do
  if [ -f "data/processed/$f" ] && [ ! -f "data/processed/archive_pilot_v2/$f" ]; then
    mv "data/processed/$f" "data/processed/archive_pilot_v2/$f"
    echo "Archived old pilot file: data/processed/$f -> archive_pilot_v2/$f"
  fi
done

# Ensure Docker network + persistent Python site-packages volume exist
docker network inspect docker_bd04-net >/dev/null 2>&1 || docker network create docker_bd04-net
docker volume inspect bd04-pydeps >/dev/null 2>&1 || docker volume create bd04-pydeps

echo "=== Starting S1_dev Spark cluster + bd04-driver ==="
docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true

docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
  -p 7077:7077 -p 8080:8080 \
  -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
  -v "$REPO/data/parquet:/data/parquet:ro" \
  -v "$REPO/data/spark-events:/tmp/spark-events" \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
  /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master

for i in 1 2; do
  docker run -d --name "docker-spark-worker-$i" --network docker_bd04-net \
    --cpus=2 --memory=3072m --cap-add=NET_ADMIN \
    -e SPARK_WORKER_CORES=2 -e SPARK_WORKER_MEMORY=1536m \
    -v "$REPO/data/parquet:/data/parquet:ro" \
    -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
    /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 2 --memory 1536m
done

docker run -d --name bd04-driver --network docker_bd04-net \
  --memory=3072m -w /workspace \
  -v "$REPO:/workspace" \
  -v "$REPO/data/parquet:/data/parquet:ro" \
  -v "$REPO/data/spark-events:/tmp/spark-events" \
  -v bd04-pydeps:/opt/bd04-pydeps \
  -e HOME=/tmp \
  -e SPARK_MASTER_URL=spark://spark-master:7077 \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
  sleep infinity

sleep 6
docker ps --format 'table {{.Names}}\t{{.Status}}'

echo "=== Ensuring pinned Python deps in persistent bd04-pydeps volume ==="
docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  if [ ! -f /opt/bd04-pydeps/.deps_ok_v1 ]; then
    apt-get update -qq && apt-get install -y -qq --no-install-recommends python3-pip >/dev/null
    pip3 install --no-cache-dir -q --target /opt/bd04-pydeps \
      numpy==1.26.4 pandas==2.2.2 pyarrow==17.0.0 pyyaml==6.0.2 sqlglot==25.20.1 \
      scipy==1.13.1 gensim==4.3.3 scikit-learn==1.5.1 statsmodels==0.14.2 duckdb==1.1.3 matplotlib==3.9.2
    pip3 install --no-cache-dir -q --target /opt/bd04-pydeps --index-url https://download.pytorch.org/whl/cpu torch==2.4.1
    touch /opt/bd04-pydeps/.deps_ok_v1
  fi
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:$PY4J
  python3 -c "import pyspark, torch, sqlglot, pandas, gensim; print(\"driver ready: pyspark\", pyspark.__version__, \"torch\", torch.__version__)"
'

echo "=== Verifying tpch_sf1 Hive catalog statistics ==="
docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:$PY4J
  export SPARK_HOME=/opt/spark
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077
  python3 -c "
from bd04.common import config
from bd04.common.spark_session import create_spark_session
hw = config.load(\"configs/hw_source.yaml\", kind=\"hw\")
spark = create_spark_session(hw, \"S1_dev\", app_name=\"bd04-stage1-check\")
spark.sparkContext.setLogLevel(\"ERROR\")
spark.sql(\"USE tpch_sf1\")
tbls = [r.tableName for r in spark.sql(\"SHOW TABLES\").collect()]
print(\"tpch_sf1 tables:\", len(tbls), sorted(tbls))
desc = spark.sql(\"DESCRIBE EXTENDED tpch_sf1.lineitem\").collect()
print(\"lineitem Statistics:\", [r.data_type for r in desc if r.col_name == \"Statistics\"])
spark.stop()
"
'

echo "=== Running resumable Stage 1 collection: TPC-H SF1 v0..v4 (110 queries) on S1_dev (timeout_s=300) ==="
T_ALL0=$(date +%s)
for v in 0 1 2 3 4; do
  TV0=$(date +%s)
  echo ">>> [Stage 1] Variant v${v} START ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
  docker exec --user root bd04-driver bash -lc "
    set -euo pipefail
    PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
    export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
    export SPARK_HOME=/opt/spark
    export HOME=/tmp
    export SPARK_MASTER_URL=spark://spark-master:7077
    export PYTHONUNBUFFERED=1
    python3 -m bd04.plan_extractor \
      --dataset tpch --sf 1 --hw configs/hw_source.yaml --alloc S1_dev \
      --variant ${v} --timeout-s 300 \
      --plans-out data/processed/plans_v2.jsonl \
      --runs-out data/processed/runs_v2.parquet
  "
  TV1=$(date +%s)
  echo "<<< [Stage 1] Variant v${v} DONE in $((TV1 - TV0))s"
done
T_ALL1=$(date +%s)
echo "=== [Stage 1] ALL 5 variants COMPLETE in $((T_ALL1 - T_ALL0))s ==="

docker exec --user root bd04-driver bash -lc '
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:$PY4J
  python3 -c "
import json, pandas as pd
from bd04.plan_extractor.labels import summarize_missing_stats
seen = {}
with open(\"data/processed/plans_v2.jsonl\") as f:
    for line in f:
        p = json.loads(line)
        key = (p[\"query_uid\"], p[\"plan_id\"], p[\"hw_id\"], p[\"alloc_id\"])
        if key not in seen:
            seen[key] = p
        else:
            om = sum(1 for n in seen[key][\"nodes\"] if float(n.get(\"est_rows\", -1)) < 0)
            nm = sum(1 for n in p[\"nodes\"] if float(n.get(\"est_rows\", -1)) < 0)
            if nm < om:
                seen[key] = p
print(\"Stage 1 unique (query, plan, hw, alloc) records:\", len(seen))
print(\"Stage 1 missing stats:\", summarize_missing_stats(list(seen.values())))
runs = pd.read_parquet(\"data/processed/runs_v2.parquet\")
print(\"Stage 1 runs:\", len(runs), \"unique run_keys:\", runs[\"run_key\"].nunique(), \"unique queries:\", runs[\"query_uid\"].nunique())
print(\"Stage 1 status:\", runs[\"status\"].value_counts().to_dict())
print(\"Stage 1 median latency_s:\", round(float(runs[\"latency_s\"].median()), 3))
"
'
