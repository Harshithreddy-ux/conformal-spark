#!/usr/bin/env bash
set -euo pipefail
REPO=/mnt/c/Users/msi/.gemini/antigravity/scratch/bd04-uncertainty-cost-model
mkdir -p "$REPO/data/spark-events" "$REPO/data/spark-warehouse" "$REPO/data/parquet"
docker network inspect docker_bd04-net >/dev/null 2>&1 || docker network create docker_bd04-net
docker rm -f bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 2>/dev/null || true
docker run -d --name bd04-spark-master --hostname spark-master --network docker_bd04-net --network-alias spark-master -p 7077:7077 -p 8080:8080 -e SPARK_MASTER_HOST=spark-master -e SPARK_MASTER_PORT=7077 -e SPARK_MASTER_WEBUI_PORT=8080 -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.master.Master
for i in 1 2; do
  docker run -d --name "docker-spark-worker-$i" --network docker_bd04-net --cpus=2 --memory=3072m --cap-add=NET_ADMIN -e SPARK_WORKER_CORES=2 -e SPARK_WORKER_MEMORY=1536m -v "$REPO/data/parquet:/data/parquet:ro" -v "$REPO/data/spark-events:/tmp/spark-events" apache/spark:3.5.3-scala2.12-java17-python3-ubuntu /opt/spark/bin/spark-class org.apache.spark.deploy.worker.Worker spark://spark-master:7077 --cores 2 --memory 1536m
done
sleep 6
docker ps --format 'table {{.Names}}\t{{.Status}}'
