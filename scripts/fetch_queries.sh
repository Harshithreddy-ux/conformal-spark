#!/usr/bin/env bash
set -euo pipefail

# Fetches benchmark SQL queries as {query_id}-v0.sql under data/queries/{dataset}/
# - TPC-H & TPC-DS from Apache Spark tag v3.5.3
# - JOB from github.com/gregrahn/join-order-benchmark

SPARK_TAG="${SPARK_TAG:-v3.5.3}"
OUT_ROOT="${1:-data/queries}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

mkdir -p "$OUT_ROOT/tpch" "$OUT_ROOT/tpcds" "$OUT_ROOT/job"

echo "Cloning Apache Spark ($SPARK_TAG) SQL resources (sparse checkout)..."
git clone --depth 1 --branch "$SPARK_TAG" --filter=blob:none --sparse \
  https://github.com/apache/spark.git "$TMP_DIR/spark"
git -C "$TMP_DIR/spark" sparse-checkout set \
  sql/core/src/test/resources/tpch \
  sql/core/src/test/resources/tpcds

for f in "$TMP_DIR/spark/sql/core/src/test/resources/tpch/"*.sql; do
  [ -f "$f" ] || continue
  base="$(basename "$f" .sql)"
  cp "$f" "$OUT_ROOT/tpch/${base}-v0.sql"
done

for f in "$TMP_DIR/spark/sql/core/src/test/resources/tpcds/"*.sql; do
  [ -f "$f" ] || continue
  base="$(basename "$f" .sql)"
  cp "$f" "$OUT_ROOT/tpcds/${base}-v0.sql"
done

echo "Cloning join-order-benchmark..."
git clone --depth 1 https://github.com/gregrahn/join-order-benchmark.git "$TMP_DIR/job"
for f in "$TMP_DIR/job/"[0-9]*.sql; do
  [ -f "$f" ] || continue
  base="$(basename "$f" .sql)"
  cp "$f" "$OUT_ROOT/job/${base}-v0.sql"
done

echo "Counts:"
echo "  tpch:  $(find "$OUT_ROOT/tpch" -name '*-v0.sql' | wc -l)"
echo "  tpcds: $(find "$OUT_ROOT/tpcds" -name '*-v0.sql' | wc -l)"
echo "  job:   $(find "$OUT_ROOT/job" -name '*-v0.sql' | wc -l)"
