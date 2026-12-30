# BD-04 Technical Report Draft — Uncertainty-Aware Learned Cost Model with Few-Shot Hardware Adaptation

> **Status:** DRAFT — Results section intentionally left **blank** until Step 3 completes.
> **Citation policy:** Only primary papers actually opened during this work are cited in the References section (currently Li et al., 2024). All other background methods are marked `[CITATION PENDING]` until their primary PDFs are opened and verified.
> **Scope notice:** All runs use resource-constrained Docker hardware profiles on a single laptop (`TPC-H SF1`, `S1_dev` / `T1_dev`). Scope deviations `R1`–`R21` in `docs/deviations.md` remain **NOT APPROVED** pending guide approval.

---

## 1. Introduction

Distributed SQL engines such as Apache Spark rely on cost-based query optimization (Catalyst) and Adaptive Query Execution (AQE) to select physical execution plans. Accurate runtime prediction is challenging in distributed environments because execution latency depends nonlinearly on physical plan structure, join implementations (e.g., broadcast hash join vs. sort-merge join vs. shuffled hash join), underlying data distributions, and allocated executor resources (Li et al., 2024).

Li et al. (2024) proposed **DRAL** (Data-driven Resource-Aware LSTM), a deep neural cost model for Spark SQL that encodes physical plan trees, resource vectors, and data features using an LSTM backbone with node-aware and resource-aware attention. In their evaluation on Spark 2.4.7 over TPC-H SF100 and IMDB (7.2 GB), DRAL predicts point latency estimates under varying executor allocations and data insertions (Li et al., 2024). However, two practical aspects remain **unaddressed in the published evaluation** of Li et al. (2024): (i) predictions are deterministic point estimates without calibrated uncertainty intervals, leaving downstream plan selectors unable to distinguish high-confidence plans from fragile out-of-template estimates; and (ii) while DRAL evaluates executor memory scaling (1–7 GB) on IMDB, it does not evaluate low-shot adaptation across heterogeneous hardware profiles differing in storage tier, CPU, memory, and network bandwidth. *(Note: these two gaps are our observations of what Li et al., 2024 does not evaluate, not limitations self-stated by its authors; see `docs/paper_verification.md`.)*

This project (**BD-04**) extends the core plan-tree, resource-aware design of Li et al. (2024) on Apache Spark 3.5.3 with:
1. **Quantile Deep Ensemble + Conformalized Quantile Regression (CQR)** `[CITATION PENDING]` producing `[lower_5, median, upper_95]` latency intervals targeting 90% empirical coverage, with censored handling of timed-out runs.
2. **Few-Shot Hardware Adaptation** (`K ∈ {5, 10, 20}` target calibration queries) via ridge-regularized affine recalibration (`few_shot_affine`) and L2-SP head fine-tuning (`few_shot_head`) with leave-one-query-out conformal recalibration.
3. **Risk-Averse Plan Selection** choosing the Catalyst-generated candidate plan minimizing the predicted 95th-percentile upper bound (`argmin upper_s`), evaluated against default Catalyst + AQE, a point-estimate base model (`li2024`), median selection, and a pairwise-ranking comparator (`leap_style`).

Not in scope: building a new optimizer, custom join enumeration, or custom physical operators.

---

## 2. Related Work

### 2.1 Base Model: DRAL (Li et al., 2024)

Li et al. (2024) formulate distributed query cost estimation as predicting execution plan latency from a physical plan tree $p_i = \{S_i, N_i\}$, a normalized resource vector $R_e$, and data features. Key design elements verified directly from the published PDF (*Information Sciences* 670, 120650) are:

- **Encoding (Sec. 4):** Each physical plan node is encoded with (a) Word2Vec node-semantic embeddings over operators, columns, tables, and predicate conditions, and (b) an in-degree/out-degree adjacency matrix $S_i$ ($+1$ for child, $-1$ for parent, $0$ otherwise) ordered by execution order. Seven resource features (`Node`, `Core`, `Executor`, `E-Core`, `E-Memory`, `N-throughput`, `D-throughput`) are normalized by system maxima `r_j / max(r_j)`.
- **Data Features (Sec. 4.4, Table 3):** Local node-level features $D_L = \{\text{Card-in}, \text{T-width}, \text{A-length}\}$ are obtained via unsupervised cardinality estimation (`DeepDB`, cited as `[11]` in Li et al., 2024 `[PRIMARY PDF NOT YET OPENED]`). Global workload/table features $D_G$ (`R-size`, `T-RDD`, `T-size`, `T-row`, `A-distinct`, `A-null`, `A-type`) are fused at the prediction layer.
- **Model & Training (Sec. 5):** An LSTM processes the fused plan sequence, followed by an adaptive node-aware attention layer over child nodes and a resource-aware attention layer (latent dimension $K = 32$) conditioned on $R_e$. The prediction layer minimizes raw-scale Mean Squared Error (MSE). Exact LSTM hidden size, Word2Vec dimension, dense widths, optimizer, batch size, and learning rate are not specified in the 2024 PDF.
- **Evaluation (Sec. 6):** Evaluated on Spark 2.4.7 + Hadoop 2.6.5 using TPC-H SF100 (5,000 queries on Ali Cloud: 5 nodes × 12 cores, 48 GB) and IMDB 7.2 GB (6,000 queries on Tencent Cloud: 4 nodes × 4 cores, 16 GB), taking the mean of 3 runs over up to 3 Catalyst plans per multi-join query. Reported Table 5 DRAL metrics are `RE=0.101, MSE=0.461, COR=0.992, R²=0.979` on IMDB and `RE=0.169, MSE=1.915, COR=0.989, R²=0.980` on TPC-H SF100 *(note: Table 8 bold DRAL IMDB reports `MSE=0.531, COR=0.984, R²=0.975`)*. Q-error, interval coverage, and p95 workload latency are not reported.
- **Authors' stated drawbacks & future work:** In Sec. 2.2 (p. 4), the authors note regarding learning-based relational database methods that they entail *"the time required to collect training data and a lack of interpretability."* In Sec. 7 (p. 18), they state future work focuses on *"expediting the training of workloads with significant gaps"*, swiftly adapting to *"new workloads with different query paradigms"*, and considering *"resource costs associated with user queries in cloud environments."*

### 2.2 Additional Related Lines (Primary PDFs Pending)

The project design draws conceptually on the following methods whose **primary PDFs have not yet been opened** in this workspace; no claims about their detailed experimental results are made until primary PDFs are read and verified:
- RAAL (ICDE 2022 predecessor to DRAL) — `[CITATION PENDING]`
- Deep Ensembles & Conformalized Quantile Regression (CQR) — `[CITATION PENDING]`
- Word2Vec, DeepDB, and pairwise learning-to-rank query plan selection (LEAP) — `[CITATION PENDING]`
- Team literature review survey (`docs/Big_data_project_literature_review.pdf`, 2026) tracks 20 studies from 2024–2026; primary PDFs must be opened before citing them in the final submission.

---

## 3. Method

### 3.1 Candidate Plan Extraction & Non-Invasive CBO Statistics

For each SQL query, six Spark 3.5.3 sessions (`spark.newSession()`) apply the hint sets in `configs/hintsets.yaml` (`H0_default`, `H1_no_bhj`, `H2_bhj_100m`, `H3_merge`, `H4_shj`, `H5_cbo_order`) with AQE enabled (`spark.sql.adaptive.enabled=true`). Join hints are injected into every join-containing `SELECT` via `sqlglot`. Pre-execution physical plans are unwrapped from `AdaptiveSparkPlan` (`inputPlan()`), normalized by stripping expression IDs (`#123`, `plan_id=45`), and deduplicated by `plan_id` (first 12 hex chars of SHA-1 of pre-order `depth|text`).

**`est_rows` extraction fix:** Because Spark defaults to `spark.sql.cbo.enabled=false`, `logicalLink().get().stats().rowCount()` is undefined on ~97.6% of nodes under `H0..H4` even when `ANALYZE TABLE ... COMPUTE STATISTICS FOR ALL COLUMNS` exists in the Hive catalog. During `parse_jvm_plan(...)` only, `spark.sql.cbo.enabled` is temporarily set to `"true"` and visited logical-plan stats caches are invalidated to read `est_rows` from catalog statistics; the prior setting is restored and stats caches re-invalidated in a `finally:` block so `H0_default` executes unchanged. On duplicate `plan_id` merge, `candidates.py` retains the node stats list with fewer missing `est_rows`.

### 3.2 Feature Representation & Base Encoder (`li2024`)

Following the core structure of Li et al. (2024) with explicit audit fixes (`docs/deviations.md`, `docs/paper_verification.md`):
- **Node semantics (`node_sem [B, N, 64]`):** Gensim skip-gram Word2Vec (`dim=64, window=5, min_count=1, epochs=30`) fit **strictly on the training fold**.
- **Explicit operator identity (`node_op [B, N, 23]`):** One-hot encoding over 23 canonical Spark operators (`configs/features.yaml:op_vocab`) so join and operator types reach the model directly without Word2Vec dilution.
- **Structure (`node_struct [B, N, N]`, `N=256`):** Directed adjacency matrix (`+1` child, `-1` parent, `0` otherwise).
- **Node statistics (`node_stats [B, N, 12]`):** `log1p(est_rows)` and `log1p(est_bytes)` normalized by fixed maxima, explicit binary missingness flags (`rows_missing`, `bytes_missing`), and an 8-d table embedding from an unsupervised symmetric autoencoder (`32-16-8-16-32`, MSE, 200 epochs, Adam `1e-3`) trained on per-table Parquet statistics (no query runtimes).
- **Plan-level join summary (`plan_joins [B, 5]`):** Counts of the 5 join operators in `configs/features.yaml:join_ops`.
- **Resources (`res [B, 12]`):** 12 normalized configuration/hardware features (`configs/features.yaml:res_order`).

A 1-layer LSTM (`hidden=64`) feeds child-masked node-aware attention (`attn_dim=32`) and resource-aware attention (`attn_dim=32`). The pooled vector `[P, M, res, root node_stats, plan_joins]` passes through `Linear → ReLU → Dropout(0.1) → Linear → ReLU` (`[128, 64]`) into a point head predicting `ln(latency_s)` (`D5`). Training uses AdamW (`lr=1e-3`, `weight_decay=1e-4`, `batch=64`, `max_epochs=100`, `patience=10`, `grad_clip=1.0`).

### 3.3 Label Hygiene, Quantile Ensemble & Conformal Calibration

`aggregate_plan_labels` enforces:
- `status='failed'` plans are **excluded from training and calibration labels** (preventing fast OOM-crash runtimes from corrupting cost estimates), retained in evaluation, and counted as failures if selected (`count_failed_selections`).
- `status='timeout'` plans are **retained as censored lower bounds** (`timeout_s`) in training (censored MSE / censored pinball loss), calibration, and coverage evaluation — never mixed with `ok` runs via median.

The uncertainty model is a deep ensemble of $M=5$ independent seeds (`2026..2030`), each with a non-crossing quantile head outputting $q_{50}=m$, $q_{05}=m-\text{softplus}(d_{\text{lo}})$, and $q_{95}=m+\text{softplus}(d_{\text{hi}})$, trained with censored mean pinball loss for $\tau \in \{0.05, 0.50, 0.95\}$. Member quantiles are averaged in log space (`epistemic_std` = std of $q_{50}$). Split CQR on source validation templates computes $E_i = \max(\hat q_{05,i} - y_i, y_i - \hat q_{95,i})$ and sets $\hat Q$ to the $\lceil 0.9(n+1)\rceil$-th smallest score (`guarantee=false` if index exceeds $n$).

### 3.4 Few-Shot Hardware Adaptation & Risk-Averse Selection

Given $K \in \{5, 10, 20\}$ target calibration queries (`calib_pool` only, enforced by `assert_calib_only`), encoder/Word2Vec/autoencoder weights remain frozen:
- **`few_shot_affine` (primary):** Weighted ridge regression toward identity ($y = a + b \cdot q_{50}$, $\lambda_a=0.1$, $\lambda_b=5.0$, per-query inverse-plan weighting) shifting all three quantiles identically relative to $q_{50}$.
- **`few_shot_head`:** Per-member quantile-head fine-tuning with pinball loss + L2-SP (`1e-2`) for 100 Adam steps (`lr=1e-3`).
- **Recalibration:** Leave-one-query-out conformal scoring over the $K$ queries (max nonconformity score per query; `guarantee=false` fallback when $\lceil 0.9(K+1)\rceil > K$).

Plan selection (`risk_averse_selector`) evaluates Catalyst's candidate plans and chooses `argmin upper_s` (`rule=upper`) or `argmin median_s` (`rule=median`), breaking ties toward `default_plan_id` then lexicographic `plan_id`. A pairwise-ranking comparator (`leap_style`) shares the exact same encoder architecture and candidate sets, trained with BCE on same-query plan pairs differing by `> 5%`.

---

## 4. Experimental Setup

- **Engine & Stack:** Apache Spark `3.5.3` (Scala 2.12, OpenJDK 17) in Docker (`run_mode=docker`), Python `3.10`, PyTorch `2.4.1`, pinned in `requirements.lock`. No Python UDFs.
- **Resource-Constrained Hardware Profiles (NOT two physical clusters):**
  - `source` (`S1_dev`): 2 executors × 1.5 GB RAM, 2 cores each, `shuffle_partitions=32`, 1 GB driver, `memoryOverhead=512m`.
  - `target` (`T1_dev`): 2 executors × 1.0 GB RAM, 1 core each, `shuffle_partitions=16`, 1 GB driver, `memoryOverhead=512m`.
  - Note: Both profiles execute on the same physical laptop CPU without `blkio_config`, `tc netem`, or host `drop_caches` (`R1`–`R5`, `R18`–`R20`, **NOT APPROVED**).
- **Workload & Splits:** TPC-H **SF1** (`data/parquet/tpch/sf1`, `lineitem = 6,001,215` rows), all **22 templates × 5 variants (`v0..v4`) = 110 queries** (15 templates perturbed via `make_variants.py`; 7 templates `q1, q9, q11, q13, q16, q17, q21` perturbed via TPC-H-standard substitutions in `scripts/add_tpch_variants.py`, `R21` **NOT APPROVED**).
  - 5-fold template-grouped split (`data/processed/splits_sf1.csv`, zero template leakage across `train`/`val`/`calib_pool`/`test`).
  - Calibration pool sizes per fold: **`[25, 20, 20, 20, 25]`** (every fold `>= 20`), with 5 seeded nested round-robin repeats (`rep=0..4`, `K=5 ⊂ K=10 ⊂ K=20`).
- **Execution Protocol:** 1 discarded warm-up + 3 measured runs (`noop` write sink) per `(query_uid, plan_id, hw_id, alloc_id)` with shuffled plan order and job-group timeout cancellation. End-to-end latency (`exp4`) runs variant-0 test queries live in seeded interleaved order with measured planning + inference `selection_ms`, `plan_id` re-application assertion, and per-query-median regression flags (`latency > 1.10 × default` and `latency - default > 1.0 s`).
- **Statistical Tests (`exp5`):** Paired Wilcoxon signed-rank tests aggregated by template (`split_group`), Holm-Bonferroni correction within metric family, and template-bootstrap 95% CIs for coverage differences (`10,000` bootstrap samples, `seed=2026`).

---

## 5. Results

> **[BLANK — TO BE POPULATED ONLY AFTER STEP 3 (`retrain & rerun exp1–exp5 on new TPC-H SF1 v0..v4 data`) COMPLETES.]**

- **5.1 Base Model Reproduction (`exp1`):** _TBD_
- **5.2 Uncertainty Calibration & Coverage (`exp2`):** _TBD_
- **5.3 Few-Shot Hardware Adaptation (`exp3`, `K ∈ {0, 5, 10, 20}` vs `target_only`):** _TBD_
- **5.4 Live Interleaved End-to-End Latency (`exp4`):** _TBD_
- **5.5 Ablations & Statistical Significance (`exp5`):** _TBD_

---

## 6. Limitations and Threats to Validity

1. **Scope reduction & unapproved deviations (`R1`–`R21`):** Due to absence of a ≥32 GB native Linux host, evaluation is restricted to TPC-H SF1 (110 queries, 22 templates) with `S1_dev`/`T1_dev` laptop profiles; TPC-H SF10, TPC-DS, JOB, and multi-allocation source training (`S1/S2/S3`) are deferred. All deviations remain **NOT APPROVED** pending guide review.
2. **Lack of real I/O and network throttling:** Both `S1_dev` and `T1_dev` share the same physical laptop CPU without verified `blkio_config` / `tc netem` throttling or symmetric host `drop_caches`. Consequently, resource features entered from config YAML are not `fio`-measured values, and hardware separation may fall below `T1.7`'s `1.3×` threshold.
3. **Constant source resource vector:** With only one source allocation (`S1_dev`), `res` does not vary across source training rows, preventing the resource-aware attention layer from learning true resource-scaling slopes during source training.
4. **Template count & statistical power:** TPC-H has only 22 distinct templates; even with 5 variants per template, template-level paired tests (`n=22`) have limited statistical power, and variants share join structure with `v0`.
5. **Conformal exchangeability:** Test templates differ from calibration templates and candidate plans of a single query are correlated, so split CQR and leave-one-query-out recalibration provide **empirical** coverage measurements, not strict finite-sample distribution-free guarantees.
6. **Per-plan risk heuristic:** Selecting `argmin upper_s` minimizes a per-plan upper bound heuristic, not a formal bound on total workload latency.
7. **Differences from Li et al. (2024):** As detailed in `docs/paper_verification.md`, our base model uses an unsupervised table-stats autoencoder (not DeepDB), log-runtime targets (not raw MSE), Spark 3.5.3 (not 2.4.7), explicit one-hot operator/join/missingness features, and TPC-H SF1 (not SF100 / IMDB 7.2 GB). Published Table 5/6 metrics in Li et al. (2024) are therefore not directly apples-to-apples comparable.

---

## References (Opened Primary Papers Only)

- Li, Y., Wang, L., Wang, S., Sun, Y., Zheng, B., & Peng, Z. (2024). A learned cost model for big data query processing. *Information Sciences*, 670, 120650. https://doi.org/10.1016/j.ins.2024.120650
