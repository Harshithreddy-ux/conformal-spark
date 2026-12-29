# Native Linux Host Checklist (≥32 GB RAM, Official `docs/` Profiles)

Use this checklist when moving BD-04 off the development laptop onto a native Linux x86_64 host. **Do not run source and target stacks at the same time.**

## Official Profiles (`configs/hw_source.yaml` & `configs/hw_target.yaml`)

| Profile | `hw_id` | Executors × RAM | Cores/Exec | Shuffle Part. | Driver RAM | `memoryOverhead` | Worker `mem_limit` | Storage | Network |
|---|---|---|---|---|---|---|---|---|---|
| `S1` (primary) | `source` | `2 × 8 GB` | `4` | `64` | `4 GB` | `1g` | `9728m` | NVMe, unthrottled | `10 Gbps`, no netem |
| `S2` | `source` | `4 × 4 GB` | `2` | `64` | `4 GB` | `1g` | `5632m` | NVMe, unthrottled | `10 Gbps`, no netem |
| `S3` | `source` | `2 × 4 GB` | `2` | `32` | `4 GB` | `1g` | `5632m` | NVMe, unthrottled | `10 Gbps`, no netem |
| `T1` (primary) | `target` | `2 × 3 GB` | `2` | `32` | `4 GB` | `1g` | `4608m` | `200/120 MB/s` `blkio_config` | `1 Gbps` `tc tbf` |

*Experiment config defaults (`configs/experiments.yaml`):* `timeout_s: 300`, `warmup_runs: 1`, `measured_runs: 3`, `folds: 5`, `ks: [0, 5, 10, 20]`, `reps: 5`, `seed: 2026`, `regression: {ratio: 1.10, min_delta_s: 1.0}`, `bootstrap_samples: 10000`.

## Phase A — Host & Environment Setup

- [ ] Verify native Linux x86_64 (not WSL2), `>= 8` physical cores, `>= 32 GB` RAM, `>= 200 GB` free SSD, and `cgroup2fs` on `/sys/fs/cgroup`.
- [ ] Review and run `bash scripts/setup_linux_host.sh` (installs OpenJDK 17, Python 3.10 venv with pinned deps, `fio`, `iproute2`, pulls `apache/spark:3.5.3-scala2.12-java17-python3-ubuntu`, builds driver image, creates `docker/docker-compose.throttle.yml`).
- [ ] Confirm `lsblk -o NAME,TYPE,SIZE,MOUNTPOINT` matches `path:` in `docker/docker-compose.throttle.yml`.
- [ ] Confirm `pytest -q` passes inside `.venv`.
- [ ] Confirm repo remains **PRIVATE** and no raw `/data/` files are tracked in git.

## Phase B — Datasets, Hive Catalog & Splits

- [ ] Generate Parquet: TPC-H SF1 & SF10, TPC-DS SF1 & SF10, JOB 50% & 100% (`get_job.sh` records IMDB SHA-256).
- [ ] Fetch queries (`bash scripts/fetch_queries.sh`), generate variants (`python scripts/make_variants.py`), build zero-leakage splits (`python scripts/make_splits.py`).
- [ ] Verify `calib_pool >= 20` queries in **every** fold (5 folds) so `K ∈ {5, 10, 20}` are distinct nested sets.
- [ ] Load all tables into the persistent Hive catalog (`python scripts/load_tables.py --all --hw configs/hw_source.yaml --alloc S1`) — confirm `ANALYZE TABLE ... COMPUTE STATISTICS FOR ALL COLUMNS` ran for every table.
- [ ] Run `DESCRIBE EXTENDED tpch_sf1.lineitem` and confirm `Statistics` shows row count + bytes and column stats exist.
- [ ] Run `--dry-run` on 3 queries (`q3`, `q5`, `q8`) and verify `est_rows` missingness is `< 10%` overall and `0%` on `FileScan` and `Join` nodes (via `parse.py` CBO stats extraction fix).
- [ ] Back up `data/` outside the workspace (`python scripts/backup_data.py --src data --dest-root <external-dir>`).

## Phase C — Hardware Throttling & `T1.7` Gate

- [ ] Start `source / S1` (`--scale spark-worker=2`), run `spark_session --smoke`, confirm `Spark version: 3.5.3` and `2` non-driver executors.
- [ ] Run `fio` inside a source worker and record measured read/write MB/s in `data/processed/hw_measured_source.json`.
- [ ] Run `scripts/collect.sh --pilot --hw configs/hw_source.yaml --alloc S1`, measure average latency, and recompute total collection hours (`ENV_AND_HW_SETUP.md §6`; if over budget, log cuts in exact order: `S3` → TPC-H `v3..v4` → TPC-DS `v1`).
- [ ] Tear down `source`. Start `target / T1` with `-f docker/docker-compose.throttle.yml`, apply `tc qdisc replace dev eth0 root tbf rate 1gbit burst 32mbit latency 400ms` to each worker, and confirm via `tc qdisc show dev eth0`.
- [ ] Drop page cache (`sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`) before measuring `fio` inside a target worker; record `data/processed/hw_measured_target.json`.
- [ ] Verify target `fio` throughput is genuinely throttled vs source (if not, **STOP** — do not claim storage throttling).
- [ ] Run pilot on `target / T1` and run `python -m bd04.plan_extractor --audit`.
- [ ] **GATE `T1.7`:** Confirm common-query median latency ratio `target / source >= 1.3×`. If `< 1.3×`, **STOP** and diagnose before full collection.

## Phase D — Full Collection, Training, Live `exp4` & Backup

- [ ] Record `cache_policy` (`drop_caches` before each `(query, plan)` group on **both** source and target for symmetry) in `.meta.json`.
- [ ] Collect `source`: `S1`, `S2`, then `S3` (tear down cleanly between allocations). Use `timeout_s=300` from `configs/experiments.yaml` (never mix timeout scales).
- [ ] Back up `data/` after each allocation completes (`backup_data.py` + verify `SHA256SUMS.txt`).
- [ ] Collect `target`: `T1` (`blkio_config` + `tc tbf` active, `drop_caches` symmetric).
- [ ] Audit combined dataset: `python -m bd04.plan_extractor --audit` (`0` missing queries, `total runs == unique run_keys`, confirm `status` counts for `ok` / `failed` / `timeout`).
- [ ] Train fold models (`max_epochs=100`, `reps=5` for `K ∈ {5, 10, 20}`, clean `aggregate_plan_labels` keeping `failed` out of train/calib and `timeout` as censored lower bounds).
- [ ] Run **live interleaved `exp4`** on `target / T1` (and `source / S1`):
  ```bash
  python experiments/exp4_end_to_end_latency.py --hw configs/hw_target.yaml --alloc T1 --dataset tpch --sf 1 --models-dir data/models
  ```
  (Pass `--no-cache` if you want every selector to re-execute independently even when two methods pick the same `plan_id`.)
- [ ] Validate all 5 CSV schemas via `scripts/check_csv_schema.py results/csv/exp{1..5}*.csv`.
- [ ] Verify `catalyst_aqe` has `0` regressions on both `source` and `target`, report `count_failed_selections` for every method, and inspect `p_holm` across all Exp5 comparisons.
- [ ] Update `docs/deviations.md` (note same physical CPU threat-to-validity unless `target` ran on a second machine with `run_mode: cluster`).
- [ ] Final external backup of `data/` (including `data/models/`) with `SHA256SUMS.txt`.
