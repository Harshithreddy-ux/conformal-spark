#!/usr/bin/env bash
set -euo pipefail

# Resume Item 7 (JOB sf100, pre-registered 10 seeded queries) inside remaining 3600s budget (total Items 6+7 < 2.5h).
REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
cd "$REPO"

START_EPOCH=$(date +%s)
MAX_SECS=3600
remaining() { echo $(( MAX_SECS - ($(date +%s) - START_EPOCH) )); }
JOB_10="13d,14b,17d,1c,27b,27c,30a,31a,32a,9b"

docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true

# 1. Resume S1_dev (5/10 already saved; runner skips completed queries!)
echo "=== [Item 7 resume] S1_dev (rem=$(remaining)s) ==="
docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
  -p 7077:7077 -p 8080:8080 -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
  -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master
for i in 1 2; do
  docker run -d --name "docker-spark-worker-$i" --network docker_bd04-net --cpus=2 --memory=3072m \
    -e SPARK_WORKER_CORES=2 -e SPARK_WORKER_MEMORY=1536m \
    -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 2 --memory 1536m
done
docker run -d --name bd04-driver --network docker_bd04-net --memory=3072m -w /workspace \
  -v "$REPO:/workspace" -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" -v bd04-pydeps:/opt/bd04-pydeps \
  -e HOME=/tmp -e SPARK_MASTER_URL=spark://spark-master:7077 \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu sleep infinity
sleep 6

timeout "$(remaining)" docker exec --user root bd04-driver bash -lc "
  set -euo pipefail
  PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
  export SPARK_HOME=/opt/spark HOME=/tmp SPARK_MASTER_URL=spark://spark-master:7077 PYTHONUNBUFFERED=1
  python3 -m bd04.plan_extractor \
    --dataset job --sf 100 --hw configs/hw_source.yaml --alloc S1_dev \
    --queries ${JOB_10} --variant 0 --timeout-s 120 \
    --plans-out data/processed/job_subset_plans.jsonl \
    --runs-out data/processed/job_subset_runs.parquet
" || echo "WARNING: Item 7 S1_dev stopped early (exit $?)"
docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true

# 2. Run T1_slow with whatever time remains inside 3600s cap
REM=$(remaining)
if [ "$REM" -gt 120 ]; then
  echo "=== [Item 7 resume] T1_slow (rem=${REM}s) ==="
  docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
    -p 7077:7077 -p 8080:8080 -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
    -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master
  docker run -d --name docker-spark-worker-1 --network docker_bd04-net --cpus=1 --memory=2048m --cap-add=NET_ADMIN \
    -e SPARK_WORKER_CORES=1 -e SPARK_WORKER_MEMORY=1g \
    -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 1 --memory 1g
  docker run -d --name bd04-driver --network docker_bd04-net --memory=3072m -w /workspace \
    -v "$REPO:/workspace" -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" -v bd04-pydeps:/opt/bd04-pydeps \
    -e HOME=/tmp -e SPARK_MASTER_URL=spark://spark-master:7077 \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu sleep infinity
  sleep 6
  docker exec --user root docker-spark-worker-1 bash -lc "
    command -v tc >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq --no-install-recommends iproute2 >/dev/null)
    tc qdisc replace dev eth0 root tbf rate 200mbit burst 32mbit latency 400ms
    tc qdisc show dev eth0
  " || echo "WARNING: tc qdisc failed"
  timeout "$REM" docker exec --user root bd04-driver bash -lc "
    set -euo pipefail
    PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
    export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
    export SPARK_HOME=/opt/spark HOME=/tmp SPARK_MASTER_URL=spark://spark-master:7077 PYTHONUNBUFFERED=1
    python3 -m bd04.plan_extractor \
      --dataset job --sf 100 --hw configs/hw_target.yaml --alloc T1_slow \
      --queries ${JOB_10} --variant 0 --timeout-s 120 \
      --plans-out data/processed/job_subset_plans.jsonl \
      --runs-out data/processed/job_subset_runs.parquet
  " || echo "WARNING: Item 7 T1_slow stopped early (exit $?)"
  docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
fi
echo "=== [Item 7 resume] DONE in $(($(date +%s) - START_EPOCH))s ==="
