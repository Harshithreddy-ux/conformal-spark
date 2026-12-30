#!/usr/bin/env bash
set -euo pipefail

echo "=== Starting S1_dev Spark + bd04-driver ==="
docker start bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 bd04-driver
sleep 6

docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/workspace/src:/opt/spark/python:$PY4J
  export SPARK_HOME=/opt/spark
  export PATH=$SPARK_HOME/bin:$PATH
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077

  echo "=== [A] Re-run 5-query pilot (q1,q3,q5,q6,q10, v0) on S1_dev with extract_stats=False in runner ==="
  rm -f data/processed/plans.jsonl data/processed/runs.parquet
  T0=$(date +%s)
  python3 -m bd04.plan_extractor \
    --dataset tpch --sf 1 --hw configs/hw_source.yaml --alloc S1_dev \
    --queries q1,q3,q5,q6,q10 --variant 0 --timeout-s 300
  T1=$(date +%s)
  ELAPSED=$((T1 - T0))
  echo "=== Pilot S1_dev wall-clock elapsed: ${ELAPSED}s ==="

  echo "=== [B] Live exp4 smoke test on q3 (source/S1_dev, using existing checkpoints) ==="
  T2=$(date +%s)
  python3 experiments/exp4_end_to_end_latency.py \
    --splits data/processed/splits_sf1.csv \
    --plans data/processed/plans.jsonl \
    --runs data/processed/runs.parquet \
    --hw configs/hw_source.yaml --alloc S1_dev \
    --dataset tpch --sf 1 --queries q3 \
    --models-dir data/models \
    --allow-partial-methods \
    --out data/processed/exp4_pilot_smoke.csv
  T3=$(date +%s)
  echo "=== Live exp4 smoke test (q3) elapsed: $((T3 - T2))s ==="

  echo "=== [C] Pilot est_rows missingness + ETA estimate ==="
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
est_total_2x = est_s1_h * 2.0
est_total_23x = est_s1_h * 2.3
print(f\"Linear S1_dev (110 queries): {est_s1_h:.2f} h ({per_q:.1f} s/query)\")
print(f\"Projected total S1_dev + T1_dev (2.0x): {est_total_2x:.2f} h | (2.3x conservative): {est_total_23x:.2f} h\")
e4 = pd.read_csv(\"data/processed/exp4_pilot_smoke.csv\")
print(\"exp4 smoke rows:\", len(e4), \"methods:\", e4[\"method\"].unique().tolist(), \"mean selection_ms:\", e4.groupby(\"method\")[\"selection_ms\"].mean().round(1).to_dict())
"
'
