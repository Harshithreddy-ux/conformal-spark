# docs/deviations.md — Approved and Pending Deviations

| ID | Deviation | Reason | Status | Guide Approval |
|---|---|---|---|---|
| D1 | TPC data from DuckDB's tpch/tpcds generators | Reproducible; fallback is the official dbgen/dsdgen kits | Pending | — |
| D2 | JOB at 50% and 100% by movie-key sampling | IMDB has no scale factor | Pending | — |
| D3 | Literal-perturbed query variants for training | 22 TPC-H templates are too few. End-to-end totals use variant 0 only | Pending | — |
| D4 | Candidate plans from hints and confs | Spark's planner does not return alternative physical plans to the user | Pending | — |
| D5 | Log-runtime target | Stabilizes training across four orders of magnitude | Pending | — |
| D6 | LEAP-style is reported on latency and pairwise accuracy, not Q-error or coverage | It ranks plans and predicts no runtime | Pending | — |

## Actual TPC-H SF1 Run Deviations vs `docs/` — **NOT APPROVED**

Every item below differs from `docs/PROJECT_SPEC.md`, `docs/ARCHITECTURE.md`, `docs/DATA_AND_SCHEMAS.md`, `docs/ENV_AND_HW_SETUP.md`, or `docs/ANTIGRAVITY_TASKS.md` and is explicitly marked **NOT APPROVED**.

| ID | Category | Docs Specification | Actual Run (`9427d4a` / `1610821`) | Status |
|---|---|---|---|---|
| R1 | Executor memory & overhead | `S1`: `2×8 GB`, `S2`: `4×4 GB`, `S3`: `2×4 GB`, `T1`: `2×3 GB`; `driver_memory_gb: 4`; `memoryOverhead: 1g` | `S1_dev`: `2×1.5 GB`, `T1_dev`: `2×1 GB`; `driver_memory_gb: 1`; `memoryOverhead: 512m` | **NOT APPROVED** |
| R2 | Executor cores & shuffle partitions | `S1`: `4` cores (`64` partitions), `S2`: `2` cores (`64`), `S3`: `2` cores (`32`), `T1`: `2` cores (`32`) | `S1_dev`: `2` cores (`32` partitions), `T1_dev`: `1` core (`16` partitions) | **NOT APPROVED** |
| R3 | Number of source allocations | 3 source allocations (`S1`, `S2`, `S3`) so `res` varies during training (`ENV_AND_HW_SETUP.md §2`) | Single source allocation (`S1_dev` only); `res` is constant across all source training rows | **NOT APPROVED** |
| R4 | Storage throttling & cache policy | `blkio_config` throttling on target, `fio` measurement stored in `data/processed/hw_measured_{hw_id}.json`, `drop_caches` before each (query, plan) | No `blkio_config`, no `fio` measurement file, no `drop_caches`; unmeasured config numbers (`2000/1200` vs `200/120` MB/s) entered `res` | **NOT APPROVED** |
| R5 | Network throttling | `tc qdisc add dev eth0 root tbf rate 1gbit burst 32mbit latency 400ms` on target | Not applied on `T1_dev` containers | **NOT APPROVED** |
| R6 | Query timeout | `timeout_s: 300` (`configs/experiments.yaml`), timeout labels stored as `300 s` | Source collected with `--timeout-s 60`, target collected with `--timeout-s 45`; mixed timeout scales (`45 s` vs `60 s`) | **NOT APPROVED** |
| R7 | Datasets & scale factors | TPC-H SF1 & SF10, TPC-DS SF1 & SF10, JOB 50% & 100% | TPC-H SF1 only (22 templates); TPC-H SF10, TPC-DS, and JOB not collected | **NOT APPROVED** |
| R8 | Query variants | TPC-H `v0..v4` (5 variants), TPC-DS `v0..v1` (2 variants) | TPC-H `v0` only (no perturbed training variants used) | **NOT APPROVED** |
| R9 | Calibration pool size & repeats | `calib_pool >= 20` queries (fail loudly if `< 20`), `K ∈ {5, 10, 20}` nested, `reps = 5` (`0..4`) | Actual `calib_pool` sizes `[5, 4, 4, 4, 5]` per fold; `K=5, 10, 20` produced identical rows (`guarantee=false`); only `rep=0` | **NOT APPROVED** |
| R10 | Training epochs | `max_epochs: 100` (`configs/model.yaml`) | `ep_override = 60` in `scripts/run_tpch_sf1_pipeline.py` (comment even says `40`) | **NOT APPROVED** |
| R11 | Exp4 execution & `selection_ms` | Live randomized interleaved executions on target & source with plan re-application + `plan_id` assertion; measured planning + inference `selection_ms` | Reused recorded `runs.parquet` latencies without re-execution; hardcoded `selection_ms` (`0.1` ms for `li2024`/`leap_style`, `0.2` ms for ensemble/adapted methods) | **NOT APPROVED** |
| R12 | Exp4 `is_regression` rule | Post-pass on **per-query median** (`DATA_AND_SCHEMAS.md §5`) | Computed per individual run (`run_idx`) against `default_median_s` and aggregated via `.any()`, falsely flagging `catalyst_aqe` on `target q21` (`run=2`: `8.17s` vs `3.66s` median) and `source q3` (`run=0`: `2.75s` vs `0.74s` median) | **NOT APPROVED** |
| R13 | Exp4 missing method configs | `few_shot_affine` upper `K=5` and `K=20` included (`T5.3`) | Omitted from `exp4_end_to_end_latency.csv` | **NOT APPROVED** |
| R14 | Exp5 missing comparisons | `ensemble_cqr vs li2024`, `upper vs median` (both hw), coverage template-bootstrap CIs, and `row_type='ablation'` rows | Omitted; only 6 target `test` rows written (`ln_q_error` and `ln_latency_s`) | **NOT APPROVED** |
| R15 | Failed & timeout plan handling | Timeouts are censored lower bounds (`300 s`); failed runs must be kept with `status` without distorting learned runtime labels | `status='failed'` (OOM crash in `2.43s`/`3.85s`) and `status='timeout'` (`45s`/`60s` mixed with `ok` runs via median) were included unfiltered in training, CQR calibration, and few-shot adaptation; selector did not penalize/filter failed candidates | **NOT APPROVED** |
| R16 | Duplicate source `plan_id`s from pilot + full runs | Unique candidate set per `(query_uid, hw_id, alloc_id)` | Pilot and full `S1_dev` runs generated different `plan_id`s for `q3` (`10` plans vs `4` on target) and `q5` (`10` plans vs `5` on target), inflating `source` plan counts in folds 1 (`27` vs `21`) and 3 (`19` vs `13`) | **NOT APPROVED** |
| R17 | Source-code/model local persistence | Raw `/data/` (`runs.parquet`, `plans.jsonl`, `splits.csv`, `data/models/`) retained for re-running | Original `/data/` folder is not present on local disk in the current environment (`2026-12-28`); only committed files at `1610821` exist locally after re-cloning from private GitHub | **NOT APPROVED** |
| R18 | Single-host CPU | Target ideally distinct hardware (`run_mode: cluster`) or clearly flagged | Both `S1_dev` and `T1_dev` ran on the same physical laptop CPU | **NOT APPROVED** |
