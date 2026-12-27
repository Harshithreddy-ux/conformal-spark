#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/raw/imdb}"
mkdir -p "$OUT_DIR"

echo "Downloading JOB schema.sql from github.com/gregrahn/join-order-benchmark..."
curl -fsSL "https://raw.githubusercontent.com/gregrahn/join-order-benchmark/master/schema.sql" -o "$OUT_DIR/schema.sql"
sha256sum "$OUT_DIR/schema.sql" > "$OUT_DIR/SHA256SUMS"

ARCHIVE_URL="${JOB_IMDB_URL:-http://homepages.cwi.nl/~boncz/job/imdb.tgz}"
ARCHIVE_PATH="$OUT_DIR/imdb.tgz"

if [ ! -f "$ARCHIVE_PATH" ]; then
  echo "Downloading IMDB CSV dump from $ARCHIVE_URL..."
  curl -fL "$ARCHIVE_URL" -o "$ARCHIVE_PATH"
fi

echo "Recording SHA-256 of $ARCHIVE_PATH..."
sha256sum "$ARCHIVE_PATH" >> "$OUT_DIR/SHA256SUMS"

echo "Extracting $ARCHIVE_PATH into $OUT_DIR..."
tar -xzf "$ARCHIVE_PATH" -C "$OUT_DIR"
echo "Done. Files in $OUT_DIR:"
ls -lh "$OUT_DIR" | head -n 30
