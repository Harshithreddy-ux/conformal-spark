#!/usr/bin/env bash
set -euo pipefail

# Stage 5 pilot: Load TPC-DS SF1 into Hive + run 5-query S1_dev pilot (isolated outputs).
REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
cd "$REPO"

docker network inspect docker_bd04-net >/dev/null 2>&1 || docker network create docker_bd04-net
docker volume inspect bd04-pydeps >/dev/null 2>&1 || docker volume create bd04-pydeps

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
    --cpus=2 --memory=3072m \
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

echo "=== [Stage 5] Loading tpcds_sf1 into Hive (timed) ==="
T0=$(date +%s)
docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:$PY4J
  export SPARK_HOME=/opt/spark
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077
  export PYTHONUNBUFFERED=1
  python3 scripts/load_tables.py --dataset tpcds --sf 1 --hw configs/hw_source.yaml --alloc S1_dev --parquet-root /data/parquet
'
T1=$(date +%s)
echo "=== [Stage 5] tpcds_sf1 Hive load DONE in $((T1 - T0))s ==="

echo "=== [Stage 5] 5-query TPC-DS SF1 pilot on S1_dev (q1,q3,q7,q12,q19, v0, timeout=120s) ==="
P0=$(date +%s)
docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:$PY4J
  export SPARK_HOME=/opt/spark
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077
  export PYTHONUNBUFFERED=1
  python3 -m bd04.plan_extractor \
    --dataset tpcds --sf 1 --hw configs/hw_source.yaml --alloc S1_dev \
    --queries q1,q3,q7,q12,q19 --variant 0 --timeout-s 120 \
    --plans-out data/processed/stage5_tpcds_pilot_plans.jsonl \
    --runs-out data/processed/stage5_tpcds_pilot_runs.parquet
'
P1=$(date +%s)
echo "=== [Stage 5] TPC-DS SF1 5-query pilot DONE in $((P1 - P0))s ==="

docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
