# BD-04 Final Report: Uncertainty-Aware Learned Cost Model with Few-Shot Hardware Adaptation

**Course:** 22AIE312 Big Data (Unit 3)  
**Team:** Pujari Harshith (`CH.SC.U4AIE24057`), Kaluvoyi Charan Teja (`CH.SC.U4AIE24032`)  
**Base Paper:** Li et al. (2024), *"A Learned Cost Model for Big Data Query Processing"*, *Information Sciences* 670, 120650 (`https://doi.org/10.1016/j.ins.2024.120650`)  
**Repository:** `https://github.com/Harshithreddy-ux/conformal-spark` (Apache-2.0)

> **Reporting Standard:** All experimental numbers below come directly from recorded Apache Spark 3.5.3 executions stored in `results/csv/v2/`. No values are mocked, hand-edited, or tuned on test queries. Earlier Review 1 numbers (`a106373`) are kept untouched in `results/csv/` for comparison.

---

## 1. Problem Statement

Learned cost models for big data query processing predict execution time from physical plan trees and allocated cluster resources. However, the base model (Li et al., 2024) produces only point estimates and offers no confidence measure for a prediction. When cluster hardware changes, a point model trained on the old environment must be retrained with new labels.

This project addresses both gaps for Apache Spark 3.5.3. First, we extend a Li et al.-style deep cost model with an ensemble of quantile heads and Conformalized Quantile Regression (CQR) to output calibrated 90% prediction intervals `[lower_s, median_s, upper_s]`. Second, we adapt the model to a different hardware profile using only a small calibration set of $K \in \{5, 10, 20\}$ target queries without retraining the encoder. Third, we select among Catalyst's candidate physical plans using risk-averse upper-bound scoring and compare against default Catalyst + AQE and a LEAP-style pairwise ranker.

---

## 2. Related Work

The sole paper opened and verified directly in full during this project is **Li et al. (2024)**, *Information Sciences* 670:120650 (19 pages, DOI `10.1016/j.ins.2024.120650`). That work encodes Spark physical plans into a tree-structured neural network combining semantic tokens (Word2Vec), operator features, DeepDB-style data features, and 7 allocated cluster resource features, fused at the prediction layer and trained with raw MSE on Spark 2.4.7 using TPC-H SF100 (5,000 queries) and IMDB 7.2 GB (6,000 queries).

Our implementation is a **Li et al.-style baseline**, not an exact reproduction. Differences required by our Spark 3.5.3 laptop environment—such as log-runtime targets, explicit operator/join encodings, DuckDB-generated TPC-H SF1 with 110 query variants, and two single-host Docker profiles—are documented openly in `docs/deviations.md` and marked `NOT APPROVED` pending guide review. We do not cite papers that we did not open directly.

---

## 3. Methodology

![BD-04 Block Diagram](../results/figures/v2/fig0_block_diagram.png)

1. **Candidate Plan Extraction and Statistics Fix.** For each query, Spark Catalyst enumerates up to 6 distinct candidate physical plans by applying join-hint sets and configuration toggles while keeping `default` (Catalyst + AQE) untouched as the baseline. An early audit found that 85.0% of operator nodes were missing `est_rows` because Spark defaults to `spark.sql.cbo.enabled=false`. In `parse.py`, we temporarily enable CBO solely to read Hive `ANALYZE TABLE` row and byte estimates (invalidating cached stats and restoring the session config in `finally`). Across all 420 source plans, missing `est_rows` fell from **85.0% to 4.4%** overall (**88.5% to 0.3%** on join nodes, and **0.0%** missing `est_bytes` on join nodes). We also fixed a 100-character filter-string truncation bug in `FileSourceScanExec.simpleString` so `plan_id` hashes stay stable across sessions.
2. **Base Point Model (`li2024`).** A post-order LSTM encoder processes plan nodes (Word2Vec text tokens, explicit one-hot operator and join-type vectors, log estimated rows/bytes, missingness flags, and autoencoder table embeddings) and combines the pooled representation with resource features. Training minimizes MSE on $\ln(\text{latency\_s})$. Failed executions are excluded from training labels but retained during evaluation and counted as selector failures; timeouts are kept as censored lower bounds.
3. **Uncertainty Model and CQR (`ensemble_raw`, `ensemble_cqr`).** We train $M = 5$ independent quantile models with pinball loss outputting `[q05, q50, q95]` in log space, targeting 90% coverage. Split CQR computes nonconformity scores $E_i = \max(q_{05,i} - y_i, y_i - q_{95,i})$ on the held-out source validation fold and shifts intervals by $\hat{Q}$ to produce `[exp(q05 - Qhat), exp(q50), exp(q95 + Qhat)]`.
4. **Few-Shot Hardware Adaptation.** Using a strictly disjoint calibration pool (`calib_pool` of 20–25 queries per fold across 5 template-grouped folds in `data/processed/splits_sf1.csv`), we evaluate:
   - `zero_shot` ($K = 0$): frozen source ensemble with source $\hat{Q}$.
   - `few_shot_affine` ($K \in \{5, 10, 20\}$): closed-form weighted ridge regression $y = a + b \cdot q_{50}$ shrunk toward identity $(0, 1)$, paired with leave-one-query-out (LOQO) conformal recalibration. For $K = 5$, $\lceil 0.9(5+1) \rceil = 6 > 5$, so we fall back to $\max(\hat{Q}_{\text{src}}, \max E)$ with `guarantee = false`.
   - `few_shot_head` ($K \in \{5, 10, 20\}$): encoder strictly frozen; only quantile heads are fine-tuned with L2-SP regularization toward source weights, followed by LOQO conformal recalibration.
   - `target_only` ($K = -1$): a fresh $M = 5$ ensemble trained strictly on the target `calib_pool`.
   - $K = 50$ is explicitly skipped because the minimum `calib_pool` size on TPC-H SF1 (`v0..v4`) is 20 queries.
5. **Risk-Averse Selection and Baselines.** At query time, the `upper` rule picks the candidate plan minimizing `upper_s`, while `median` minimizes `median_s`. We compare against `catalyst_aqe` (default Spark plan, `selection_ms = 0`) and a `leap_style` pairwise preference ranker trained on same-query plan pairs. We also add three Stage 4 uncertainty baselines: MC-Dropout ($T = 30$ passes on `li2024`), grouped (Mondrian) CQR partitioned by join count (`j0`, `j1_2`, `j3p`), and a lightweight tabular zero-shot baseline (`HistGradientBoostingRegressor` quantile models over structural plan features, with no target-hardware labels and not claimed to reproduce any external GNN paper).

---

## 4. Experimental Setup

- **Host Machine:** Windows laptop with 12th Gen Intel Core i7-12650H (10 cores / 16 logical), 15.71 GB RAM (WSL2 limit `memory=10GB, swap=6GB`), ~220 GB free disk, plugged into AC power.
- **Software Stack:** Apache Spark 3.5.3 in Docker (`cgroup v2`), Hive metastore with `ANALYZE TABLE ... FOR ALL COLUMNS`, Python 3.10.11, PyTorch 2.4.1+cpu, DuckDB generators (`D1`).
- **Source Profile (`S1_dev`):** 2 workers × 2 cores × 1.5 GB executor memory (`shuffle_partitions=32`), no network throttling.
- **Target Profile (`T1_slow`):** 1 worker × 1 core × 1.0 GB executor memory (`shuffle_partitions=32`, matching `S1_dev`), `tc qdisc tbf 200Mbit burst 4Mb lat 400ms` **enforced** on `eth0`. Because WSL2 resolves the repository bind-mount to `C:\` (9p/drvfs, not a block device node), Docker `blkio` caps could **not** be enforced (`R24`, `NOT APPROVED`); measured inside the worker via `fio`, sequential read was `1542.2 MB/s` and write was `1333.3 MB/s`.
- **Primary Dataset (`TPC-H SF1`):** 22 templates × 5 substitution variants (`v0..v4`) = **110 queries** (`420` unique `(query, plan)` pairs, `1,260` runs per profile with `timeout_s = 300`).
  - `S1_dev`: median latency **`0.986 s`** (`1,259 ok`, `1 failed`, `0 timeout`), collected in `2h 51m 38s`.
  - `T1_slow`: median latency **`1.925 s`** (`1,244 ok`, `16 failed`, `0 timeout`), collected in `4h 14m 20s`.
  - **Measured slowdown from simulated resource and network change (`T1_slow / S1_dev`):** overall row median **`1.95×`**, per-query median **`2.10×`** (`min = 1.03×`, `max = 3.13×`, **100% of 110 queries slower**), and paired `(query, plan)` median **`2.01×`** (IQR `1.72×–2.37×`, **97.4% slower**). All 5 variants of `q5` (`15` runs) failed 3/3 times on `T1_slow` with genuine `java.lang.OutOfMemoryError` on `TorrentBroadcast` inside the `1g` executor while succeeding on `S1_dev`.

---

## 5. Results and Discussion

### 5.1 Stage 1: Base Model & CQR After `est_rows` Fix (`S1_dev`, Old vs New)

![Stage 1 Old vs New](../results/figures/v2/fig1_exp1_old_vs_new.png)

| Method | Med Q-err | P90 Q-err | P99 Q-err | MSE | RE | Raw $R^2$ | Raw COR | Log $R^2$ | Log COR | Cov (90% tgt) | Log Width |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `li2024` (old `a106373`, n=85) | 1.619 | 4.835 | 21.997 | 73.18 | 0.872 | -0.120 | -0.104 | -0.407 | -0.073 | — | — |
| **`li2024` (v2, n=420)** | 1.690 | 5.445 | **10.681** | **27.24** | 0.936 | **+0.150** | **+0.521** | **+0.189** | **+0.471** | — | — |
| `ensemble_raw` (old, n=85) | 1.736 | 3.305 | 17.632 | 67.99 | 0.760 | -0.041 | +0.093 | -0.004 | +0.236 | 0.694 | 1.879 |
| **`ensemble_raw` (v2, n=420)** | **1.448** | 3.787 | 23.873 | **32.24** | **0.640** | -0.006 | +0.175 | **+0.269** | **+0.521** | **0.810** | 2.059 |
| `ensemble_cqr` (old, n=85) | 1.736 | 3.305 | 17.632 | 67.99 | 0.760 | -0.041 | +0.093 | -0.004 | +0.236 | 0.824 | 2.479 |
| **`ensemble_cqr` (v2, n=420)** | **1.448** | 3.787 | 23.873 | **32.24** | **0.640** | **-0.006** | +0.175 | **+0.269** | **+0.521** | **0.783** | 2.266 |

Fixing `est_rows` and expanding to 110 variants moved `li2024` from negative raw $R^2$/COR (`-0.120 / -0.104`) to clearly positive values (`+0.150 / +0.521`) and cut MSE by 2.7× (`73.18 → 27.24`). The quantile ensemble achieved the lowest median Q-error (`1.448`) and strongest log-space fit (`R² = +0.269`, `COR = +0.521`), but its raw-scale $R^2$ remained slightly negative (`-0.006`) due to tail outliers (`P99 = 23.873`). Per-fold train/validation diagnostics also showed high variance on small validation folds (10–15 queries): Folds 1 and 2 stopped early (epochs 11–13), while Fold 4 overfit (train $R^2 = 0.867$, val $R^2 = -0.062$).

### 5.2 Per-Template Interval Coverage (`exp2_coverage_per_template.csv`)

![Per-Template 90% CQR Coverage](../results/figures/v2/fig2_exp2_per_template_coverage.png)

Although overall source `ensemble_cqr` coverage was `78.3%` (below the 90% target), 11 of 22 templates reached $\ge 90\%$ coverage (9 reached `100%`). Under-coverage clustered sharply in the two zero-join scan-only templates—`tpch:1` (`0%`) and `tpch:6` (`0%`)—plus `tpch:20` (`24%`) and `tpch:7` (`25%`). This shows why per-template reporting matters: marginal CQR masks systematic misses on structurally distinct query classes.

### 5.3 Stage 3: Few-Shot Hardware Adaptation — Forward and Reverse (`mean ± SD`, 5 Nested Draws)

![Few-Shot Adaptation Forward and Reverse](../results/figures/v2/fig3_exp3_few_shot_adaptation.png)

| Direction | Method | $K$ | Med Q-err | P90 Q-err | Raw $R^2$ | Raw COR | Coverage | Log Width | Guarantee | Adapt Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forward (`S1→T1`) | `zero_shot` | 0 | 1.715 | 4.166 | -0.074 | +0.190 | 0.857 | 2.191 | 100% | 0.000 s |
| Forward (`S1→T1`) | `target_only` | -1 | 2.041 | 4.095 | -0.061 | +0.042 | 0.583 | 1.932 | 80% | 25.23 s |
| Forward (`S1→T1`) | `few_shot_affine` | 5 | 1.595 ± 0.026 | 2.851 | +0.061 | +0.362 | 0.943 ± 0.005 | 3.506 | 0% | 0.0003 s |
| Forward (`S1→T1`) | `few_shot_affine` | 10 | 1.608 ± 0.037 | 2.859 | +0.062 | +0.365 | **0.910 ± 0.004** | 3.223 | 100% | 0.0005 s |
| Forward (`S1→T1`) | `few_shot_affine` | 20 | 1.623 ± 0.002 | 2.863 | +0.059 | +0.365 | **0.900 ± 0.000** | 3.035 | 100% | 0.0011 s |
| Forward (`S1→T1`) | `few_shot_head` | 5 | 1.463 ± 0.039 | 2.832 | -0.003 | +0.239 | 0.962 ± 0.002 | 3.583 | 0% | 2.82 s |
| Forward (`S1→T1`) | `few_shot_head` | 10 | **1.474 ± 0.030** | **2.819** | +0.004 | +0.269 | **0.923 ± 0.010** | **2.862** | 100% | 5.66 s |
| Forward (`S1→T1`) | `few_shot_head` | 20 | **1.470 ± 0.000** | 2.832 | +0.007 | +0.269 | **0.900 ± 0.000** | **2.647** | 100% | 12.61 s |
| Reverse (`T1→S1`) | `zero_shot` | 0 | 2.764 | 6.305 | -0.062 | +0.109 | **0.350** | 2.014 | 100% | 0.000 s |
| Reverse (`T1→S1`) | `target_only` | -1 | 1.789 | 5.158 | -0.100 | -0.113 | 0.641 | 1.585 | 80% | 30.13 s |
| Reverse (`T1→S1`) | `few_shot_affine` | 10 | **1.576 ± 0.026** | **3.182** | +0.009 | +0.272 | **0.950 ± 0.002** | 4.194 | 100% | 0.0005 s |
| Reverse (`T1→S1`) | `few_shot_affine` | 20 | **1.578 ± 0.000** | 3.238 | +0.006 | +0.265 | **0.930 ± 0.008** | 3.730 | 100% | 0.0011 s |

Under the `2.10×` forward simulated resource and network change, `zero_shot` dropped below 90% coverage (`85.7%`) and `target_only` collapsed to `58.3%` coverage with `2.041` median Q-error. Both few-shot adapters restored nominal coverage (`90.0–92.3%` at $K = 10, 20$) and narrowed intervals monotonically as $K$ increased. Under the reverse change (`T1_slow → S1_dev`), `zero_shot` coverage collapsed to **`35.0%`**; `few_shot_affine` ($K = 10$) recovered **`95.0%`** coverage in `0.5 ms` (`p = 0.000081`, `p_holm = 0.000081`, effect size `r = -0.874`). Forward `few_shot_head` ($K = 10$) vs `zero_shot` also survived Holm correction (`p = 0.0083`, `p_holm = 0.0416`, `r = -0.628`), whereas `few_shot_affine` ($K = 10$) vs `zero_shot` did not (`p = 0.483`, `p_holm = 1.0`).

### 5.4 Stage 3: Live Randomized Interleaved End-to-End Latency (`exp4`)

![Live Interleaved Exp4 Latency](../results/figures/v2/fig4_exp4_live_latency.png)

| Hardware | Method | Exec Sum (s) | **Total incl. Planning (s)** | Med `selection_ms` | P95 Exec (s) | P95 Total (s) | Regressions | Failed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `T1_slow` | `li2024:median:K0` | **41.10** | 61.78 | 804.4 | **5.07** | 7.10 | 0 | 0 |
| `T1_slow` | `ensemble_cqr:upper:K0` | 42.64 | 63.07 | 820.9 | **5.07** | 7.11 | 1 | 0 |
| `T1_slow` | `few_shot_affine:upper:K10` | 42.64 | 63.09 | 812.6 | **5.07** | 7.11 | 1 | 0 |
| `T1_slow` | `catalyst_aqe:default:K0` | 46.48 | **46.48** | **0.0** | 5.92 | **5.92** | 0 | 0 |
| `T1_slow` | `leap_style:rank:K0` | 50.25 | 70.52 | 802.5 | 5.74 | 7.29 | 3 | **1** *(OOM)* |
| `S1_dev` | `catalyst_aqe:default:K0` | **19.93** | **19.93** | **0.0** | 2.11 | **2.11** | 0 | 0 |
| `S1_dev` | `li2024:median:K0` | 21.68 | 43.58 | 889.0 | **2.03** | 3.96 | 1 | 0 |
| `S1_dev` | `ensemble_cqr:upper:K0` | 22.28 | 44.22 | 873.0 | **2.03** | 3.98 | 1 | 0 |
| `S1_dev` | `leap_style:rank:K0` | 25.44 | 46.30 | 828.0 | 2.17 | 3.98 | 2 | 0 |

This live test shows an important systems trade-off. **Overall, we do not beat default Catalyst + AQE.** Once real candidate-planning overhead (`~0.8 s/query`, `20.68 s` cumulative for `li2024` and `20.71 s` for `few_shot_affine K=10` on `T1_slow`, `21.90 s` on `S1_dev`) is included, **`catalyst_aqe` wins total end-to-end latency (`total_s`) decisively on both `T1_slow` (`46.48 s` vs `61.78–63.59 s`, `p_holm = 0.0035`) and `S1_dev` (`19.93 s` vs `43.58–46.30 s`, `p_holm = 0.000003`)**. Only if planning overhead is ignored (execution time alone on `T1_slow`) were the learned selectors lower (`41.10–42.64 s` vs `46.48 s`, `p95 5.07 s` vs `5.92 s`), and **`leap_style` chose the OOM-crashing `q5-v0` plan (`1` failure, `3` regressions)** while our cost models avoided it. On short SF1 queries (`1–2 s` median), re-running Spark's planner six times costs more than the execution savings.

### 5.5 Stage 4: Additional Uncertainty Baselines & Equal-Coverage Width

![Stage 4 Equal-Coverage Width](../results/figures/v2/fig5_stage4_equal_coverage.png)

| `hw_id` | Method | Med Q-err | Log $R^2$ / COR | Actual Cov | Actual Width | **Eq-Cov 90% Width** |
|---|---|---:|---:|---:|---:|---:|
| `source` | `zero_shot_gbr_cqr` | 1.475 | **+0.610 / +0.796** | 0.862 | 2.555 | **1.947** |
| `source` | `ensemble_cqr` | **1.448** | +0.269 / +0.521 | 0.783 | 2.266 | 2.889 |
| `source` | `ensemble_mondrian_cqr` | **1.448** | +0.269 / +0.521 | 0.812 | 2.579 | 2.889 |
| `source` | `mc_dropout_raw` / `cqr` | 1.704 | +0.188 / +0.471 | 0.041 / 0.862 | 0.132 / 3.093 | 3.349 |
| `target` | **`ensemble_cqr`** | **1.715** | -0.047 / +0.569 | **0.857** | **2.191** | **2.648** |
| `target` | `ensemble_mondrian_cqr` | **1.715** | -0.047 / +0.569 | 0.836 | 2.503 | 2.648 |
| `target` | `zero_shot_gbr_cqr` | 2.112 | -0.007 / +0.803 | 0.729 | 2.555 | 3.013 |
| `target` | `mc_dropout_raw` / `cqr` | 1.770 | +0.017 / +0.528 | 0.057 / 0.874 | 0.123 / 3.084 | 3.461 |

Two clear patterns stand out. First, raw MC-Dropout (`Dropout(0.1)`, $T = 30$) severely underestimates uncertainty (**`4.1%–5.7%` coverage**) and remains the widest method even after CQR (`3.35–3.46`). Second, the structural tabular GBDT baseline is sharper than our neural ensemble in-distribution on `source` (**`1.947` vs `2.889`** equal-coverage width), but **under the `2.10×` simulated resource and network change (`target`), our neural `ensemble_cqr` becomes the sharpest method (`2.648` vs `3.013`)** because the tabular baseline lacks resource features. Mondrian CQR tightened width on `j1_2` (1–2 joins, `91.1–91.6%` coverage) while exposing severe under-coverage on `j0` (`q1, q6`, only 10 rows).

### 5.6 Stage 5: Scale-Up Pilots (`TPC-DS SF1`, `TPC-H SF10`, `JOB`)

| Workload | Disk (Parquet) | Gen Time & Mem | Hive Load | Pilot (`S1_dev`) | Missing `est_rows` | Projected Full Time | Status on 16 GB Laptop |
|---|---:|---:|---:|---|---|---|---|
| **TPC-H SF1** | 231.3 MB | ~10 s | ~15 s | 110 q (`1,260` runs/hw) | 4.4% (`0.3%` joins) | Actual: `2.86 h` (`S1`) + `4.24 h` (`T1`) | **Completed (primary v2)** |
| **TPC-DS SF1** | 252.6 MB | 17.7 s | 49 s | 26 q: `1,555 s` (`306 ok / 2 timeout`, 104 plans, med `0.802 s`) | 4.7% (`1.6%` joins) | `v0` (101q): `~1.68 h` (`S1`) | **Partial (`26/101`)** — stopped at `q30` (`c_last_review_date_sk` vs `c_last_review_date`) |
| **TPC-H SF10** | 2.33 GB | 99.7 s (`4 GB` cap + spill) | 65 s | 3 q: `320 s` (`12 ok / 3 fail`, `q3` OOM) | 0.0% (`0.0%` joins) | `v0..v4`: `~3.3 h+` (`S1`), `~8.2 h+` (`T1`) | **Piloted only** (OOM risk on `1g` `T1_slow`) |
| **JOB (IMDB)** | 1.18 GB `.tgz` | `2.08 MB/s` (~9.6 min dl) | Not run | Not run | — | 113 multi-way joins × 2 profiles | **Not run** (`homepages.cwi.nl` 404; working mirror `https://event.cwi.nl/da/job/imdb.tgz` probed only) |

---

## 6. Limitations

1. **Single-host Docker profiles (`R18`, `R24`):** Both `S1_dev` and `T1_slow` ran on one laptop CPU, and WSL2 could not enforce `blkio` disk throttling on the `C:\` 9p mount (`fio` read `1542 MB/s`). The real `2.10×` slowdown came from CPU, memory, and `tc tbf 200Mbit`.
2. **Primary workload scope (`R20`):** Full two-profile evaluation used TPC-H SF1 (110 queries, 22 templates). **TPC-DS SF1 is partial** (`26/101` `v0` queries on `S1_dev`, stopped at `q30`), **TPC-H SF10 is pilot only** (`3` queries on `S1_dev`), and **JOB (IMDB) was not run**. $K = 50$ could not be tested because `calib_pool` is 20–25 queries per fold.
3. **Planning overhead dominates short SF1 queries:** Live `exp4` proved that enumerating 6 candidate plans takes `~0.8 s/query`, making total end-to-end latency slower than default Catalyst + AQE on 1–2 s SF1 queries.
4. **Modest raw-scale $R^2$ and uneven per-template coverage:** `ensemble_cqr` achieved raw $R^2 = -0.006$ (log $R^2 = +0.269$) on `S1_dev` due to tail outliers, and 0-join templates (`tpch:1`, `tpch:6`) fell to `0%` coverage under marginal CQR.
5. **Small validation folds:** Training curves varied sharply across folds (10–15 validation queries per fold).
6. **In-distribution tabular baseline strength:** A lightweight structural GBDT baseline was sharper than our neural model in-distribution on `source`; the neural ensemble was sharper only under the simulated resource and network change (`target`).
7. **Baseline fidelity:** Our `li2024` baseline is a Li et al.-style adaptation on Spark 3.5.3, not an exact reproduction of Li et al. (2024) on Spark 2.4.7 / SF100.

---

## 7. Conclusion

On a verified `2.10×` simulated resource and network change in Spark 3.5.3 Docker (`S1_dev → T1_slow`), adding `est_rows` statistics and 110 query variants turned a negative-fit point baseline into a positive model (`R² = +0.150`, `COR = +0.521`). Quantile ensembles with conformal recalibration restored nominal 90% coverage across both forward (`90.0–92.3%`) and reverse (`93.0–95.0%`) simulated resource and network changes using $K = 10$–$20$ calibration queries, far outperforming uncalibrated MC-Dropout (`4–6%` coverage) and target-only retraining (`58–64%` coverage). **We do not beat default Catalyst + AQE overall:** our live interleaved evaluation shows that candidate-plan enumeration overhead (`~0.8 s/query`, `20.7 s` cumulative on `T1_slow`) outweighs execution savings on short SF1 queries, motivating larger workloads or lower-overhead plan enumeration as future work.

---

## 8. AI Use Statement

This project used an AI coding and research assistant (Antigravity / Gemini) to help scaffold repository modules, debug Spark 3.5.3 Catalyst plan-parsing and `est_rows` extraction issues, generate data-collection and evaluation scripts, produce matplotlib figures, and draft this report text. All reported experimental numbers come from real, unmocked Apache Spark 3.5.3 Docker executions recorded in `results/csv/v2/` and backed up with SHA-256 checksums. Every deviation from the original specification is logged as `NOT APPROVED` in `docs/deviations.md`. The student authors reviewed, verified, and take responsibility for the submitted work.

---

## 9. Team Contributions *(to be completed truthfully by the team)*

- **Pujari Harshith (`CH.SC.U4AIE24057`):** `[Fill in your exact contributions here before submission.]`
- **Kaluvoyi Charan Teja (`CH.SC.U4AIE24032`):** `[Fill in your exact contributions here before submission.]`

---

## 10. References

1. Li, et al. (2024). *A Learned Cost Model for Big Data Query Processing.* Information Sciences, 670, 120650. https://doi.org/10.1016/j.ins.2024.120650 *(opened and verified directly from PDF).*
