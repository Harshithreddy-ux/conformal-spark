#!/usr/bin/env bash
set -euo pipefail

# Stage 2: Constrained, throttled target profile (T1_slow) + fio measurement + 5-query pilot check.
# Tests whether blkio (--device-read-bps / --device-write-bps) and tc netem are genuinely enforced on WSL2 cgroup v2.
# STOPS loudly if target/source common-query median latency ratio < 1.3x.
REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
cd "$REPO"

ALLOC="${1:-T1_slow}"
MODE="${2:-pilot}"   # "pilot" or "full"
READ_BPS="${BD04_READ_BPS:-104857600}"     # 100 MiB/s
WRITE_BPS="${BD04_WRITE_BPS:-62914560}"    # 60 MiB/s
TC_RATE="${BD04_TC_RATE:-200mbit}"

BACKING_SRC="$(findmnt -no SOURCE -T "$REPO")"
BASE_DEV="$(lsblk -no PKNAME "$BACKING_SRC" 2>/dev/null || true)"
if [ -n "$BASE_DEV" ]; then
  BLK_DEV="/dev/$BASE_DEV"
else
  BLK_DEV="$BACKING_SRC"
fi
echo "Backing block device detected: $BLK_DEV (from $BACKING_SRC)"

docker network inspect docker_bd04-net >/dev/null 2>&1 || docker network create docker_bd04-net
docker volume inspect bd04-pydeps >/dev/null 2>&1 || docker volume create bd04-pydeps

echo "=== Starting Stage 2 target Spark cluster ($ALLOC) ==="
docker rm -f bd04-driver bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true

docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master \
  -p 7077:7077 -p 8080:8080 \
  -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 \
  -v "$REPO/data/parquet:/data/parquet:ro" \
  -v "$REPO/data/spark-events:/tmp/spark-events" \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
  /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master

# 1 worker, 1 core, 1g executor memory, 2g container mem_limit (+ blkio if supported by kernel/device)
BLKIO_FLAGS=()
if [ -b "$BLK_DEV" ]; then
  BLKIO_FLAGS=(--device-read-bps "${BLK_DEV}:${READ_BPS}" --device-write-bps "${BLK_DEV}:${WRITE_BPS}")
  echo "Applying blkio caps: read=${READ_BPS} B/s, write=${WRITE_BPS} B/s on ${BLK_DEV}"
else
  echo "WARNING: $BLK_DEV is not a block device node inside WSL2; proceeding without blkio flag (CPU/mem/tc still applied)"
fi

docker run -d --name docker-spark-worker-1 --network docker_bd04-net \
  --cpus=1 --memory=2048m --cap-add=NET_ADMIN "${BLKIO_FLAGS[@]}" \
  -e SPARK_WORKER_CORES=1 -e SPARK_WORKER_MEMORY=1g \
  -v "$REPO/data/parquet:/data/parquet:ro" \
  -v "$REPO/data/spark-events:/tmp/spark-events" \
  apache/spark:3.5.3-scala2.12-java17-python3-ubuntu \
  /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 1 --memory 1g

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

echo "=== Applying tc netem (${TC_RATE}) on worker eth0 (if tc available) ==="
docker exec --user root docker-spark-worker-1 bash -lc "
  if command -v tc >/dev/null 2>&1; then
    tc qdisc replace dev eth0 root tbf rate ${TC_RATE} burst 32mbit latency 400ms
    tc qdisc show dev eth0
  else
    apt-get update -qq && apt-get install -y -qq --no-install-recommends iproute2 fio >/dev/null
    tc qdisc replace dev eth0 root tbf rate ${TC_RATE} burst 32mbit latency 400ms
    tc qdisc show dev eth0
  fi
" || echo "WARNING: tc qdisc failed (kernel sch_tbf may be unavailable)"

if [ "$MODE" = "pilot" ]; then
  echo "=== Running fio quick check inside worker (256 MB sequential read) ==="
  docker exec --user root docker-spark-worker-1 bash -lc '
    command -v fio >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq --no-install-recommends fio >/dev/null)
    fio --name=bd04_chk --filename=/tmp/fio_test --size=128M --bs=1M --rw=write --direct=1 --numjobs=1 --output-format=json > /tmp/fio_w.json 2>/dev/null || true
    fio --name=bd04_chk_r --filename=/tmp/fio_test --size=128M --bs=1M --rw=read --direct=1 --numjobs=1 --output-format=json > /tmp/fio_r.json 2>/dev/null || true
    python3 -c "
import json, pathlib
for lbl, p in ((\"write\", \"/tmp/fio_w.json\"), (\"read\", \"/tmp/fio_r.json\")):
    try:
        d = json.loads(pathlib.Path(p).read_text())
        bw = d[\"jobs\"][0][lbl][\"bw_bytes\"] / (1024*1024)
        print(f\"fio target {lbl}: {bw:.1f} MB/s\")
    except Exception as e:
        print(f\"fio {lbl} unavailable: {e}\")
"
    rm -f /tmp/fio_test /tmp/fio_w.json /tmp/fio_r.json
  '

  echo "=== Running 5-query target pilot (q1,q3,q5,q6,q10, v0) on $ALLOC ==="
  docker exec --user root bd04-driver bash -lc "
    set -euo pipefail
    PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
    export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
    export SPARK_HOME=/opt/spark
    export HOME=/tmp
    export SPARK_MASTER_URL=spark://spark-master:7077
    export PYTHONUNBUFFERED=1
    python3 -m bd04.plan_extractor \
      --dataset tpch --sf 1 --hw configs/hw_target.yaml --alloc ${ALLOC} \
      --queries q1,q3,q5,q6,q10 --variant 0 --timeout-s 300 \
      --plans-out data/processed/plans_v2.jsonl \
      --runs-out data/processed/runs_v2.parquet
    python3 -c \"
import pandas as pd
r = pd.read_parquet('data/processed/runs_v2.parquet')
common = set(r[r.hw_id=='source']['query_uid']) & set(r[r.hw_id=='target']['query_uid'])
sm = r[(r.hw_id=='source') & (r.query_uid.isin(common))]['latency_s'].median()
tm = r[(r.hw_id=='target') & (r.query_uid.isin(common))]['latency_s'].median()
ratio = tm / sm if sm > 0 else float('inf')
print(f'STAGE 2 PILOT RATIO (n={len(common)} common q): source={sm:.3f}s, target={tm:.3f}s, ratio={ratio:.2f}x')
if ratio < 1.3:
    print('STOP GATE: target/source median latency ratio < 1.3x!')
    raise SystemExit(2)
print('STAGE 2 PILOT GATE PASSED: ratio >= 1.3x')
\"
  "
else
  echo "=== Running FULL Stage 2 target collection: TPC-H SF1 v0..v4 (110 queries) on $ALLOC ==="
  T_ALL0=$(date +%s)
  for v in 0 1 2 3 4; do
    TV0=$(date +%s)
    echo ">>> [Stage 2] Variant v${v} START ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
    docker exec --user root bd04-driver bash -lc "
      set -euo pipefail
      PY4J=\$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
      export PYTHONPATH=/opt/bd04-pydeps:/workspace/src:/opt/spark/python:\$PY4J
      export SPARK_HOME=/opt/spark
      export HOME=/tmp
      export SPARK_MASTER_URL=spark://spark-master:7077
      export PYTHONUNBUFFERED=1
      python3 -m bd04.plan_extractor \
        --dataset tpch --sf 1 --hw configs/hw_target.yaml --alloc ${ALLOC} \
        --variant ${v} --timeout-s 300 \
        --plans-out data/processed/plans_v2.jsonl \
        --runs-out data/processed/runs_v2.parquet
    "
    TV1=$(date +%s)
    echo "<<< [Stage 2] Variant v${v} DONE in $((TV1 - TV0))s"
  done
  echo "=== [Stage 2] ALL 5 variants COMPLETE in $(($(date +%s) - T_ALL0))s ==="
fi
