#!/usr/bin/env bash
set -euo pipefail
docker start bd04-spark-master docker-spark-worker-1 docker-spark-worker-2 bd04-driver >/dev/null
sleep 6
docker exec --user root bd04-driver bash -lc '
  set -euo pipefail
  PY4J=$(ls /opt/spark/python/lib/py4j-*.zip | head -n1)
  export PYTHONPATH=/workspace/src:/opt/spark/python:$PY4J
  export SPARK_HOME=/opt/spark
  export PATH=$SPARK_HOME/bin:$PATH
  export HOME=/tmp
  export SPARK_MASTER_URL=spark://spark-master:7077

  T0=$(date +%s)
  python3 experiments/exp4_end_to_end_latency.py \
    --splits data/processed/splits_sf1.csv \
    --plans data/processed/plans.jsonl \
    --runs data/processed/runs.parquet \
    --hw configs/hw_source.yaml --alloc S1_dev \
    --dataset tpch --sf 1 --queries q3 \
    --models-dir data/models \
    --allow-partial-methods \
    --timeout-s 300 \
    --out data/processed/exp4_pilot_smoke.csv
  T1=$(date +%s)
  echo "=== Live exp4 smoke (q3) elapsed: $((T1 - T0))s ==="
  python3 scripts/check_csv_schema.py data/processed/exp4_pilot_smoke.csv || true
  python3 -c "
import pandas as pd
df = pd.read_csv(\"data/processed/exp4_pilot_smoke.csv\")
print(\"rows:\", len(df), \"methods:\", df[\"method\"].unique().tolist())
print(df.groupby([\"method\",\"rule\"])[\"total_s\",\"selection_ms\",\"latency_s\"].median().round(3).to_string())
"
'
