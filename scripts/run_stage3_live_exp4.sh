#!/usr/bin/env bash
set -euo pipefail

# Stage 3: Live randomized interleaved exp4 on v0 test queries (22 templates) with real planning + inference selection_ms.
# Usage: bash scripts/run_stage3_live_exp4.sh <target|source> <T1_slow|S1_dev> [out_csv]
REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
cd "$REPO"

HW_KEY="${1:-target}"       # "target" or "source"
ALLOC="${2:-T1_slow}"       # "T1_slow" or "S1_dev"
OUT_CSV="${3:-results/csv/v2/exp4_live_${HW_KEY}.csv}"
HW_YAML="configs/hw_${HW_KEY}.yaml"

docker network inspect docker_bd04-net >/dev/null 2>&1 || docker network create docker_bd04-net
docker volume inspect bd04-pydeps >/dev/null 2>&1 || docker volume create bd04-pydeps

echo "=== Starting live exp4 Spark cluster ($HW_KEY / $ALLOC) ==="
docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true

docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
  -p 7077:7077 -p 8080:8080 \
  -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
  -v "$REPO/data/parquet:/data/parquet:ro" \
  -v "$REPO/data/spark-events:/tmp/spark-events" \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
  /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master

if [ "$HW_KEY" = "target" ]; then
  docker run -d --name docker-spark-worker-1 --network docker_bd04-net \
    --cpus=1 --memory=2048m --cap-add=NET_ADMIN \
    -e SPARK_WORKER_CORES=1 -e SPARK_WORKER_MEMORY=1g \
    -v "$REPO/data/parquet:/data/parquet:ro" \
    -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
    /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 1 --memory 1g
else
  for i in 1 2; do
    docker run -d --name "docker-spark-worker-$i" --network docker_bd04-net \
      --cpus=2 --memory=3072m --cap-add=NET_ADMIN \
      -e SPARK_WORKER_CORES=2 -e SPARK_WORKER_MEMORY=1536m \
      -v "$REPO/data/parquet:/data/parquet:ro" \
      -v "$REPO/data/spark-events:/tmp/spark-events" \
      apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
      /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 2 --memory 1536m
  done
fi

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

if [ "$HW_KEY" = "target" ]; then
  TC_RATE="${BD04_TC_RATE:-200mbit}"
  docker exec --user root docker-spark-worker-1 bash -lc "
    command -v tc >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq --no-install-recommends iproute2 >/dev/null)
    tc qdisc replace dev eth0 root tbf rate ${TC_RATE} burst 32mbit latency 400ms
    tc qdisc show dev eth0
  " || echo "WARNING: tc qdisc failed"
fi

echo "=== Running live interleaved exp4 ($HW_KEY / $ALLOC) -> $OUT_CSV ==="
docker exec --user root bd04-driver bash -lc "
  set -euo pipefail
  PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
  export SPARK_HOME=/opt/spark
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077
  export PYTHONUNBUFFERED=1
  python3 -m experiments.exp4_end_to_end_latency \
    --hw ${HW_YAML} --alloc ${ALLOC} \
    --models-dir data/models_v2 \
    --plans data/processed/plans_v2.jsonl \
    --runs data/processed/runs_v2.parquet \
    --splits data/processed/splits_sf1.csv \
    --timeout-s 300 --cache-policy no_drop_caches \
    --fit-calibrators \
    --out ${OUT_CSV}
"
