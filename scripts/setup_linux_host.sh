#!/usr/bin/env bash
# Native Linux host setup script for BD-04 full reproduction (DO NOT RUN ON LAPTOP / WSL2).
# Follows docs/ENV_AND_HW_SETUP.md, docs/PROJECT_SPEC.md, and docs/ANTIGRAVITY_TASKS.md strictly.
#
# Requirements:
#   - Native Linux x86_64 (cgroup v2)
#   - >= 8 physical CPU cores
#   - >= 32 GB RAM (S1 needs 2 x (8g + 1.5g) workers + 4g driver ~= 23 GB; S2 needs 4 x 5.5g + 4g ~= 26 GB)
#   - >= 200 GB free SSD space
#   - Docker Engine + Docker Compose v2
#
# Usage (review first, then run on the target Linux host):
#   bash scripts/setup_linux_host.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/7] Host preflight checks (docs/ENV_AND_HW_SETUP.md §1) ==="
if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
  echo "ERROR: Expected Linux x86_64, got $(uname -s) $(uname -m)" >&2
  exit 1
fi
if grep -qi microsoft /proc/version 2>/dev/null; then
  echo "ERROR: WSL2 detected. Run full reproduction on native Linux for dependable blkio throttling." >&2
  exit 1
fi

CGROUP_FS="$(stat -fc %T /sys/fs/cgroup)"
if [ "$CGROUP_FS" != "cgroup2fs" ]; then
  echo "ERROR: Expected cgroup v2 (cgroup2fs), got $CGROUP_FS" >&2
  exit 1
fi

CORES="$(nproc)"
MEM_GB="$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)"
FREE_GB="$(df -BG "$REPO_ROOT" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')"
echo "Detected: cores=$CORES, RAM=${MEM_GB}GB, free_disk=${FREE_GB}GB, cgroup=$CGROUP_FS"

if [ "$CORES" -lt 8 ]; then
  echo "ERROR: Need >= 8 physical cores (found $CORES)." >&2
  exit 1
fi
if [ "$MEM_GB" -lt 32 ]; then
  echo "ERROR: Need >= 32 GB RAM for S1/S2 profiles (found ${MEM_GB} GB)." >&2
  exit 1
fi
if [ "$FREE_GB" -lt 200 ]; then
  echo "ERROR: Need >= 200 GB free disk space (found ${FREE_GB} GB)." >&2
  exit 1
fi

echo "=== [2/7] Install OS packages ==="
sudo apt-get update
sudo apt-get install -y openjdk-17-jdk python3.10 python3.10-venv fio iproute2 git curl jq
java -version

echo "=== [3/7] Verify Docker Engine + Compose v2 ==="
docker --version
docker compose version
docker info >/dev/null

echo "=== [4/7] Create Python 3.10 venv with exact pinned dependencies ==="
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
if [ -f requirements.lock ]; then
  pip install -r requirements.lock
  pip install --no-deps -e ".[dev]"
else
  pip install -e ".[dev]"
fi
python -c "import pyspark, torch; assert pyspark.__version__=='3.5.3'; print('pyspark', pyspark.__version__, 'torch', torch.__version__)"

echo "=== [5/7] Validate official configs (S1, S2, S3, T1) ==="
for cfg in configs/hw_source.yaml configs/hw_target.yaml configs/features.yaml configs/hintsets.yaml configs/workloads.yaml configs/model.yaml configs/experiments.yaml; do
  python -m bd04.common.config --validate "$cfg"
done

echo "=== [6/7] Pull Spark 3.5.3 image and build driver image ==="
docker pull apache/spark:3.5.3-scala2.12-java17-python3-ubuntu
docker compose -f docker/docker-compose.yml build driver

echo "=== [7/7] Write target blkio throttle override (docker/docker-compose.throttle.yml) ==="
BACKING_SRC="$(findmnt -no SOURCE -T "$REPO_ROOT")"
BASE_DEV="$(lsblk -no PKNAME "$BACKING_SRC" 2>/dev/null || true)"
if [ -n "$BASE_DEV" ]; then
  BD04_BLOCK_DEVICE="/dev/$BASE_DEV"
else
  BD04_BLOCK_DEVICE="$BACKING_SRC"
fi
echo "Detected backing block device for $REPO_ROOT: $BD04_BLOCK_DEVICE"
echo "Verify this is the physical SSD/NVMe device with: lsblk -o NAME,TYPE,SIZE,MOUNTPOINT"

cat > docker/docker-compose.throttle.yml <<EOF
# Auto-generated blkio throttle override for target profile T1 (docs/ENV_AND_HW_SETUP.md §3).
# Target caps from configs/hw_target.yaml: read=200 MiB/s (209715200 B/s), write=120 MiB/s (125829120 B/s).
services:
  spark-worker:
    blkio_config:
      device_read_bps:
        - path: ${BD04_BLOCK_DEVICE}
          rate: 209715200
      device_write_bps:
        - path: ${BD04_BLOCK_DEVICE}
          rate: 125829120
EOF

cat <<'NEXT'

=== Setup complete. Follow docs/LINUX_HOST_CHECKLIST.md for the exact run sequence ===
Do NOT run source and target stacks concurrently on the same host.

1. Generate workloads & splits:
     python scripts/gen_tpc.py --bench tpch  --sf 1 10 --out data/parquet/tpch
     python scripts/gen_tpc.py --bench tpcds --sf 1 10 --out data/parquet/tpcds
     bash scripts/get_job.sh data/raw/imdb
     python scripts/sample_job.py --fraction 100 50 --out data/parquet/job
     bash scripts/fetch_queries.sh
     python scripts/make_variants.py
     python scripts/make_splits.py

2. Source profile (S1 primary, then S2, S3):
     eval "$(python -m bd04.common.config --emit-env configs/hw_source.yaml --alloc S1)"
     docker compose -f docker/docker-compose.yml up -d --scale spark-worker="${BD04_NUM_EXECUTORS}"
     docker compose -f docker/docker-compose.yml run --rm driver python -m bd04.common.spark_session --smoke --hw configs/hw_source.yaml --alloc S1
     docker compose -f docker/docker-compose.yml run --rm driver python scripts/load_tables.py --all --hw configs/hw_source.yaml --alloc S1
     # Measure disk throughput inside a worker and save data/processed/hw_measured_source.json
     # Run pilot first (5 queries) and recompute collection time budget (ENV_AND_HW_SETUP.md §6)!
     # Before each (query, plan) group for symmetry: sync; echo 3 | sudo tee /proc/sys/vm/drop_caches
     docker compose -f docker/docker-compose.yml run --rm driver bash scripts/collect.sh --pilot --hw configs/hw_source.yaml --alloc S1
     docker compose -f docker/docker-compose.yml down

3. Target profile (T1 with blkio_config + tc netem):
     eval "$(python -m bd04.common.config --emit-env configs/hw_target.yaml --alloc T1)"
     docker compose -f docker/docker-compose.yml -f docker/docker-compose.throttle.yml up -d --scale spark-worker="${BD04_NUM_EXECUTORS}"
     for w in $(docker ps --format '{{.Names}}' | grep spark-worker); do
       docker exec --user root "$w" tc qdisc replace dev eth0 root tbf rate 1gbit burst 32mbit latency 400ms
     done
     # Measure disk throughput inside a worker with fio and save data/processed/hw_measured_target.json
     # Verify fio slowdown and T1.7 target/source median latency ratio >= 1.3x BEFORE full collection!

4. Full collection -> Audit -> Train -> Live Exp4 -> Backup:
     # Run S1, S2, S3, then T1 (timeout_s=300 from configs/experiments.yaml).
     # Audit:  python -m bd04.plan_extractor --audit
     # Backup: python scripts/backup_data.py --src data --dest-root /path/to/external/bd04-backups
     # Live Exp4: python experiments/exp4_end_to_end_latency.py --hw configs/hw_target.yaml --alloc T1 --dataset tpch --sf 1 --models-dir data/models
NEXT
