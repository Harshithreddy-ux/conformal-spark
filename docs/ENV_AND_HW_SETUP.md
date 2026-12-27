# ENV_AND_HW_SETUP.md

## 1. Host
Linux x86_64, ≥8 physical cores, ≥32 GB RAM, ≥200 GB free SSD, Docker Engine + Compose v2, cgroup v2. Windows/macOS: development only (storage throttling is not dependable there).

```bash
sudo apt-get update && sudo apt-get install -y openjdk-17-jdk python3.10-venv fio git curl
python3.10 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # pins from PROJECT_SPEC.md §4
python -c "import pyspark; assert pyspark.__version__=='3.5.3'"
```
Master and workers use `apache/spark:3.5.3-scala2.12-java17-python3-ubuntu` unchanged. `docker/Dockerfile` builds the driver: `FROM python:3.10-slim-bookworm`, install `openjdk-17-jre-headless`, then `pip install -r requirements.lock`; it runs Spark in client mode. No Python UDFs are allowed, so executors never start a Python worker.

`docker/docker-compose.yml`: services `spark-master`, `spark-worker` (scaled to `num_executors`, one executor each), `driver`. Workers set `cpus`, `mem_limit`, optional `blkio_config`, all from environment variables produced by `python -m bd04.common.config --emit-env configs/hw_*.yaml --alloc <id>`. Shared read-only volume `./data/parquet:/data/parquet`.

## 2. Hardware configs
`configs/hw_source.yaml`
```yaml
hw_id: source
run_mode: docker
storage: {tier: nvme, read_mbps: 2000, write_mbps: 1200, throttle: false}
network: {gbps: 10, netem: false}
driver_memory_gb: 4
allocations:
  S1: {num_executors: 2, cores_per_executor: 4, executor_memory_gb: 8, shuffle_partitions: 64}
  S2: {num_executors: 4, cores_per_executor: 2, executor_memory_gb: 4, shuffle_partitions: 64}
  S3: {num_executors: 2, cores_per_executor: 2, executor_memory_gb: 4, shuffle_partitions: 32}
primary_alloc: S1
```
`configs/hw_target.yaml`
```yaml
hw_id: target
run_mode: docker
storage: {tier: standard, read_mbps: 200, write_mbps: 120, throttle: true}
network: {gbps: 1, netem: true}
driver_memory_gb: 4
allocations:
  T1: {num_executors: 2, cores_per_executor: 2, executor_memory_gb: 3, shuffle_partitions: 32}
primary_alloc: T1
```
Why three source allocations: with a single allocation the `res` input is constant in training, and the model cannot learn any effect of resources, which makes zero-shot transfer meaningless.

The `read_mbps`/`write_mbps` values above are targets. Before collection, measure with `fio` inside a worker and write the **measured** values into the `res` vector (`data/processed/hw_measured_{hw_id}.json`).

`configs/features.yaml` maxima (order of `res`): `[8, 8, 32, 16, 32, 128, 4000, 3000, 25, 1, 512, 20]`; `max_nodes: 256`; `max_log_rows: 23`; `max_log_bytes: 30`.

`configs/workloads.yaml`
```yaml
spark_tag: v3.5.3
datasets:
  tpch:  {sfs: [1, 10],    variants: 5, query_dir: data/queries/tpch}
  tpcds: {sfs: [1, 10],    variants: 2, query_dir: data/queries/tpcds}
  job:   {sfs: [50, 100],  variants: 1, query_dir: data/queries/job}
perturb: {date_shift_days: 180, numeric_low: 0.8, numeric_high: 1.2}
```
(`variants` counts v0.)

`configs/model.yaml`
```yaml
word2vec: {dim: 64, window: 5, min_count: 1, epochs: 30}
data_ae: {dims: [32, 16, 8], epochs: 200, lr: 0.001}
encoder: {lstm_hidden: 64, attn_dim: 32, dense: [128, 64], dropout: 0.1}
train: {lr: 0.001, weight_decay: 0.0001, batch: 64, max_epochs: 100, patience: 10, grad_clip: 1.0}
ensemble: {members: 5, quantiles: [0.05, 0.5, 0.95], coverage: 0.90}
affine: {lambda_a: 0.1, lambda_b: 5.0}
head_finetune: {lr: 0.001, steps: 100, l2sp: 0.01}
leap: {hidden: [64, 64], min_rel_gap: 0.05}
```
`configs/experiments.yaml`
```yaml
seed: 2026
folds: 5
val_template_fraction: 0.15
ks: [0, 5, 10, 20]
reps: 5
timeout_s: 300
warmup_runs: 1
measured_runs: 3
regression: {ratio: 1.10, min_delta_s: 1.0}
bootstrap_samples: 10000
paper_reference: null   # filled in T2.4
```

## 3. Making the profiles real
- Throttle: `blkio_config.device_read_bps/device_write_bps` on `$BD04_BLOCK_DEVICE` (find with `lsblk`).
- Page cache hides disk throttling. Before each (query, plan) group on target, run `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` on the host, and do the same on source for symmetry. The warm-up run then precedes measurement; record `cache_policy` in the meta JSON. If `fio` or a full-table scan shows no slowdown, the storage difference is **not** in effect: report that.
- Network: `tc qdisc add dev eth0 root tbf rate 1gbit burst 32mbit latency 400ms` (needs `NET_ADMIN`).
- Same physical CPU on both profiles. State this as a threat to validity. If a second machine (different disk/CPU) is available, use it as `target` with `run_mode: cluster`; the schema does not change.
- Never run source and target collection at the same time on one host.

## 4. Data and tables
```bash
python scripts/gen_tpc.py --bench tpch  --sf 1 10 --out data/parquet/tpch
python scripts/gen_tpc.py --bench tpcds --sf 1 10 --out data/parquet/tpcds
bash scripts/get_job.sh data/raw/imdb          # downloads the JOB IMDB CSV dump linked from the JOB repo README; records SHA-256
python scripts/sample_job.py --fraction 100 50 --out data/parquet/job
bash scripts/fetch_queries.sh
python scripts/make_variants.py
python scripts/load_tables.py --all            # external tables + ANALYZE ... FOR ALL COLUMNS
python scripts/make_splits.py
```
IMDB CSV reading: `header=false, quote='"', escape='\\', multiLine=true`, explicit schema from the JOB repo `schema.sql`. Use a persistent catalog (`spark.sql.catalogImplementation=hive`, warehouse under `data/`) so statistics survive sessions. Database names: `{dataset}_sf{sf}`.

## 5. Common Spark conf
`spark.sql.adaptive.enabled=true`, `spark.dynamicAllocation.enabled=false`, `spark.sql.shuffle.partitions` from allocation, `spark.executor.memoryOverhead=1g`, `spark.serializer=org.apache.spark.serializer.KryoSerializer`, event log on.
Container `mem_limit` = executor memory + 1.5 GB.

## 6. Collection budget (estimate before launching)
About 430 queries per scale tier, 860 in total; assume ~3.5 distinct plans each → ~3,000 plans. Source: ×3 allocations ×4 executions ≈ 36,000 executions. Target: ×1 × 4 ≈ 12,000. At an **assumed** 20 s average that is about 200 h plus 67 h. Run `scripts/collect.sh --pilot` (TPC-H SF1, 5 queries) first, recompute from measured times, and start full collection by week 7. If it does not fit, cut in this order and log it: S3; TPC-H variants 3–4; TPC-DS v1.

This conflicts with the course schedule if left to weeks 11–13: collection must overlap model development.
