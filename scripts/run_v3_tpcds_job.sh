#!/usr/bin/env bash
set -euo pipefail

# BD-04 v3 Items 6 & 7 (RUN ONLY AFTER ITEMS 1-5 ARE COMMITTED! HARD LIMIT: 2.5 hours = 9000s).
#   Item 6: TPC-DS SF1 — exact 26 completed v0 queries on T1_slow (timeout=120s)
#   Item 7: JOB (IMDB) — pre-registered seeded 10 queries (seed=2026) on S1_dev & T1_slow (timeout=120s)
REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
cd "$REPO"

START_EPOCH=$(date +%s)
MAX_SECS=9000
remaining() { echo $(( MAX_SECS - ($(date +%s) - START_EPOCH) )); }

TPCDS_26="q1,q10,q11,q12,q13,q14a,q14b,q15,q16,q17,q18,q19,q2,q20,q21,q22,q23a,q23b,q24a,q24b,q25,q26,q27,q28,q29,q3"
JOB_10="13d,14b,17d,1c,27b,27c,30a,31a,32a,9b"
PHASE="${1:-all}"   # "item6", "item7_exec", or "all"

docker network inspect docker_bd04-net >/dev/null 2>&1 || docker network create docker_bd04-net
docker volume inspect bd04-pydeps >/dev/null 2>&1 || docker volume create bd04-pydeps

start_t1_slow() {
  docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
  docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
    -p 7077:7077 -p 8080:8080 \
    -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
    -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master
  docker run -d --name docker-spark-worker-1 --network docker_bd04-net \
    --cpus=1 --memory=2048m --cap-add=NET_ADMIN \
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
}

start_s1_dev() {
  docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
  docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
    -p 7077:7077 -p 8080:8080 \
    -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
    -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master
  for i in 1 2; do
    docker run -d --name "docker-spark-worker-$i" --network docker_bd04-net \
      --cpus=2 --memory=3072m \
      -e SPARK_WORKER_CORES=2 -e SPARK_WORKER_MEMORY=1536m \
      -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" \
      apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 2 --memory 1536m
  done
  docker run -d --name bd04-driver --network docker_bd04-net --memory=3072m -w /workspace \
    -v "$REPO:/workspace" -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" -v bd04-pydeps:/opt/bd04-pydeps \
    -e HOME=/tmp -e SPARK_MASTER_URL=spark://spark-master:7077 \
    apache/spark:3.5.3-scala2.12-java17-python3-ubuntu sleep infinity
  sleep 6
}

if [ "$PHASE" = "item6" ] || [ "$PHASE" = "all" ]; then
  echo "=== [Item 6] TPC-DS SF1 26q on T1_slow START (rem=$(remaining)s) ==="
  start_t1_slow
  timeout "$(remaining)" docker exec --user root bd04-driver bash -lc "
    set -euo pipefail
    PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
    export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
    export SPARK_HOME=/opt/spark HOME=/tmp SPARK_MASTER_URL=spark://spark-master:7077 PYTHONUNBUFFERED=1
    python3 -m bd04.plan_extractor \
      --dataset tpcds --sf 1 --hw configs/hw_target.yaml --alloc T1_slow \
      --queries ${TPCDS_26} --variant 0 --timeout-s 120 \
      --plans-out data/processed/tpcds_sf1_plans.jsonl \
      --runs-out data/processed/tpcds_sf1_runs.parquet
  " || echo "WARNING: Item 6 stopped early (exit $?)"
  docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
  echo "=== [Item 6] DONE in $(($(date +%s) - START_EPOCH))s ==="
fi

if [ "$PHASE" = "item7_exec" ]; then
  JOB_SF="${2:-100}"
  MAX_JOB="${3:-3600}"
  echo "=== [Item 7] Loading job_sf${JOB_SF} & running 10 seeded queries on S1_dev (cap=${MAX_JOB}s) ==="
  J0=$(date +%s)
  start_s1_dev
  timeout "$MAX_JOB" docker exec --user root bd04-driver bash -lc "
    set -euo pipefail
    PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
    export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
    export SPARK_HOME=/opt/spark HOME=/tmp SPARK_MASTER_URL=spark://spark-master:7077 PYTHONUNBUFFERED=1
    python3 scripts/load_tables.py --dataset job --sf ${JOB_SF} --hw configs/hw_source.yaml --alloc S1_dev --parquet-root /data/parquet
    python3 -m bd04.plan_extractor \
      --dataset job --sf ${JOB_SF} --hw configs/hw_source.yaml --alloc S1_dev \
      --queries ${JOB_10} --variant 0 --timeout-s 120 \
      --plans-out data/processed/job_subset_plans.jsonl \
      --runs-out data/processed/job_subset_runs.parquet
  " || echo "WARNING: Item 7 S1_dev stopped early (exit $?)"
  docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true

  REM_J=$(( MAX_JOB - ($(date +%s) - J0) ))
  if [ "$REM_J" -gt 120 ]; then
    echo "=== [Item 7] Running 10 seeded JOB queries on T1_slow (rem=${REM_J}s) ==="
    start_t1_slow
    timeout "$REM_J" docker exec --user root bd04-driver bash -lc "
      set -euo pipefail
      PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
      export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
      export SPARK_HOME=/opt/spark HOME=/tmp SPARK_MASTER_URL=spark://spark-master:7077 PYTHONUNBUFFERED=1
      python3 -m bd04.plan_extractor \
        --dataset job --sf ${JOB_SF} --hw configs/hw_target.yaml --alloc T1_slow \
        --queries ${JOB_10} --variant 0 --timeout-s 120 \
        --plans-out data/processed/job_subset_plans.jsonl \
        --runs-out data/processed/job_subset_runs.parquet
    " || echo "WARNING: Item 7 T1_slow stopped early (exit $?)"
    docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
  fi
  echo "=== [Item 7 exec] DONE in $(($(date +%s) - J0))s ==="
fi
