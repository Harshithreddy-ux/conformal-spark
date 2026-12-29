# results/ — Status of Results

- **Superseded run (`pilot-invalid` tag, commit `1610821`):** **MUST NOT be reported** in any paper, presentation, or portfolio (see reasons below).
- **Current `master`:** Fresh, fixed TPC-H SF1 `v0` Spark 3.5.3 rerun (`509` unique runs; `171` plan-hw labels: `167` ok, `2` failed, `2` timeout) with explicit operator/join features, missingness flags, clean `aggregate_plan_labels` (failed excluded from train/calib, timeout kept as censored lower bound), `max_epochs=100`, per-query-median `is_regression` post-pass (`catalyst_aqe` = `0`), real measured inference `selection_ms`, and external SHA-256 backup in `C:\bd04-data-backups\`.

## Remaining Caveats on Current `master` (NOT APPROVED in [docs/deviations.md](../docs/deviations.md))

1. **Target/source latency ratio `0.68×` (`R19`):** `source` median `2.207 s` vs `target` median `1.490 s` — **fails `T1.7`'s `>= 1.3×` hardware-separation gate** (no `blkio_config`/`tc netem`/`drop_caches`, `shuffle_partitions=16` vs `32`, same physical laptop CPU).
2. **Small calibration pools (`R9`):** TPC-H SF1 `v0` gives `[5, 4, 4, 4, 5]` `calib_pool` queries per fold (`rep=0` only), so `K=5, 10, 20` share effective `K=4–5` (`guarantee=false` for conformal guarantee checks).
3. **Replay `exp4` (`R11`):** `exp4` replays recorded `runs.parquet` latencies rather than executing a separate randomized interleaved live sweep (inference `selection_ms` is now genuinely measured).
4. **Workload & allocations (`R1`–`R8`, `R13`, `R14`, `R18`):** Single source allocation (`S1_dev`), laptop RAM/cores, `45 s`/`60 s` timeouts instead of `300 s`, and TPC-H SF1 `v0` only (no variants, SF10, TPC-DS, or JOB).
5. **High `est_rows` missingness:** Spark 3.5.3 omits `est_rows` on `85.0%` of nodes (`88.5%` of join nodes); `est_bytes` is missing on `1.0%` (`0.0%` of join nodes).

## Why Tag `pilot-invalid` (`1610821`) Is Invalid

1. **False regression flag on `catalyst_aqe` (`R12`):** `is_regression` was evaluated per individual run rather than on the per-query median, and aggregated with `.any()`. A single noisy run spike on `tpch-sf1-q21-v0` (`8.17 s` vs `3.66 s` default median) and `source` `tpch-sf1-q3-v0` (`2.75 s` vs `0.74 s` median) falsely flagged `catalyst_aqe` as regressing.
2. **Near-identical predictions across candidate plans (`q3`, `q5`, `q8`):** Across all 20 multi-plan queries on `target`, the median predicted median-latency spread was **`1.076×`** vs an actual measured spread of **`2.030×`** (up to `44.1×`). On `q3`, `li2024` predicted `1.0011–1.0013 s` (`1.0002×` spread), so plan selection was driven by floating-point noise rather than learned join-strategy cost differences.
3. **Failed and timeout plans leaked into training/calibration (`R15`):** `status='failed'` OOM-crash runs (`2.43 s`, `3.85 s`) were treated as normal fast runtimes during training, and `status='timeout'` runs were mixed with `ok` runs via median rather than kept as censored lower bounds.
4. **Hardcoded `selection_ms` & non-live `exp4` (`R11`):** `exp4` reused recorded `runs.parquet` latencies instead of executing selected plans live in randomized interleaved order, and wrote hardcoded `selection_ms` (`0.1` / `0.2` ms).
5. **Duplicate source `plan_id`s (`R16`):** Mixing pilot and full `S1_dev` runs created duplicate `plan_id` hashes for `q3` (`10` source plans vs `4` target) and `q5` (`10` source plans vs `5` target).
6. **Under-sized calibration pools & duplicated `K` (`R9`):** TPC-H SF1 `v0` yielded only `[5, 4, 4, 4, 5]` calibration queries per fold (`rep=0` only). Rows for `K=5`, `K=10`, and `K=20` in `exp3_few_shot_adaptation.csv` are byte-identical (`guarantee=false`).
7. **Hardware & workload deviations (`R1`–`R8`, `R10`, `R18`):** Single source allocation (`S1_dev`, constant `res` during training), laptop memory/core limits, no `blkio_config`/`fio`/`drop_caches` or `tc netem` throttling, `45 s`/`60 s` timeouts instead of `300 s`, `ep_override=60` instead of `100`, and TPC-H SF1 `v0` only (no SF10, variants, TPC-DS, or JOB).
8. **Missing raw `/data/` (`R17`):** The original gitignored `/data/` directory is absent from disk after environment reset.

Fresh, properly fixed, backed-up runs will supersede these files.
