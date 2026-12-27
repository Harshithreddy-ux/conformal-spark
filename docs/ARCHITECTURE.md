# ARCHITECTURE.md

Flow: `plan_extractor` → `base_model` features → `uncertainty_model` → `few_shot_adapter` → `risk_averse_selector`; `leap_comparator` runs beside the selector.
Schemas of stored files are in `DATA_AND_SCHEMAS.md`. Hyperparameters live in `configs/model.yaml`.

## 1. plan_extractor
**Input:** `data/queries/{dataset}/{query_id}-v{variant}.sql`, `configs/hintsets.yaml`, `configs/hw_{source,target}.yaml`.
**Output:** `data/processed/plans.jsonl`, `data/processed/runs.parquet`.

### 1.1 Candidate plans (`candidates.py`)
`configs/hintsets.yaml`:
```yaml
common: {spark.sql.adaptive.enabled: "true"}
hintsets:
  H0_default:   {conf: {}, hint: null}
  H1_no_bhj:    {conf: {spark.sql.autoBroadcastJoinThreshold: "-1",
                        spark.sql.adaptive.autoBroadcastJoinThreshold: "-1"}, hint: null}
  H2_bhj_100m:  {conf: {spark.sql.autoBroadcastJoinThreshold: "104857600",
                        spark.sql.adaptive.autoBroadcastJoinThreshold: "104857600"}, hint: null}
  H3_merge:     {conf: {}, hint: MERGE}
  H4_shj:       {conf: {}, hint: SHUFFLE_HASH}
  H5_cbo_order: {conf: {spark.sql.cbo.enabled: "true",
                        spark.sql.cbo.joinReorder.enabled: "true"}, hint: null}
```
- A join hint is injected with sqlglot into every SELECT that has a join, naming all relation aliases of that SELECT: `/*+ MERGE(a,b,c) */`.
- Run `ANALYZE TABLE ... COMPUTE STATISTICS FOR ALL COLUMNS` once after loading, for all methods alike.
- Open a fresh `spark.newSession()` per hint set so confs do not leak.
- Deduplicate by `plan_id`; store all hint sets that map to it in `hintset_aliases`.
- `default` = the plan of `H0_default`.

### 1.2 Parsing (`parse.py`)
- Take `qe = df._jdf.queryExecution()`, `plan = qe.executedPlan()`. If the root is `AdaptiveSparkPlanExec`, use `plan.inputPlan()` (the pre-execution plan, the only one known at selection time).
- Recurse over `children()` and `subqueries()`, post-order (children before parents).
- Per node: `op` = `nodeName()`; `text` = `simpleString(100)` with expression IDs (`#123`, `plan_id=45`) removed; `children` indices; `est_rows`, `est_bytes` from `logicalLink().get().stats()` when defined, else -1; `tables`.
- Normalized string for `plan_id` = pre-order join of `depth|text`.

### 1.3 Runner (`runner.py`)
CLI: `python -m bd04.plan_extractor --dataset tpch --sf 1 --hw configs/hw_source.yaml --alloc S1 [--queries q1,q3] [--dry-run]`
- Execute with `df.write.format("noop").mode("overwrite").save()`.
- Per (query, plan, alloc): 1 warm-up (discarded) + 3 measured runs. Plan order shuffled by seed.
- `latency_s` = wall clock around the action. `planning_ms` measured separately.
- Timeout 300 s via `spark.sparkContext.setJobGroup` + `cancelJobGroup` from a timer thread: `status=timeout`, `latency_s=300`. After a timed-out warm-up, record one `timeout` row and skip the remaining runs. Exceptions: `status=failed`.
- After the run record `final_plan_id` and `aqe_changed_plan`.
- `run_key` = sha1(query_uid, plan_id, hw_id, alloc_id, run_idx).

## 2. base_model (`method=li2024`)
### 2.1 Features (`features.py`, limits in `configs/features.yaml`)
| Tensor | Shape | Content |
|---|---|---|
| `node_sem` | [B, N, 64] | word2vec (gensim skip-gram, dim 64, window 5, min_count 1, 30 epochs) over node `text` tokens; mean per node. Fit on train fold only. `<unk>` = zero |
| `node_struct` | [B, N, N] | S[i,j]=+1 if j is a child of i, -1 if j is the parent, else 0 |
| `node_stats` | [B, N, 10] | log1p(est_rows), log1p(est_bytes) scaled by fixed maxima, plus 8-d data embedding |
| `res` | [B, 12] | see below |
| `mask` | [B, N] | bool |

N = 256. A plan with more nodes raises an error (raise N in config; never truncate).

`res` order, each divided by the fixed maximum in `features.yaml`:
`[num_executors, cores_per_executor, executor_memory_gb, driver_memory_gb, total_cores, total_executor_memory_gb, disk_read_mbps, disk_write_mbps, net_gbps, storage_is_nvme, shuffle_partitions, data_size_gb]`

**Data embedding** `[VERIFY-2024]`: the 2024 article says data features are learned without supervision; the exact method was not available. Implementation: per table, a 32-d vector (log rows, log bytes, column count, mean/max of log NDV ratio and null ratio, 25 padded equi-width histogram bins averaged over numeric columns) → autoencoder 32-16-8-16-32 (MSE, 200 epochs, Adam 1e-3). A node gets the mean embedding of its `tables`, zeros if none.

**"Independent semantics removed"** `[VERIFY-2024]`: default tokenization drops alias suffixes, expression IDs and file paths, and maps literals to `<num>`, `<str>`, `<date>`.

### 2.2 Network (`model.py`), following RAAL
```
x = concat(node_sem, node_struct, node_stats)          # [B,N,64+256+10=330]
h = LSTM(input=330, hidden=64, layers=1)(x)            # [B,N,64]
# node-aware attention: for node i, over its direct children only
a_ij = softmax_j∈children(i)( q(h_i)·k(h_j)/sqrt(32) ) # q,k: Linear(64,32)
p_i  = Σ_j a_ij h_j      (zeros for leaves)
P    = masked_mean_i(p_i)                              # [B,64]
# resource-aware attention
b_i  = softmax_i( r(res)·s(h_i)/sqrt(32) )             # r: Linear(12,32), s: Linear(64,32)
M    = Σ_i b_i h_i                                     # [B,64]
z    = concat(P, M, res, root node_stats)              # [B,150]
emb  = Dropout(0.1)(ReLU(Linear(150,128)(z)));  emb = ReLU(Linear(128,64)(emb))   # [B,64]
y    = Linear(64,1)(emb)                               # ln(latency_s)
```
`encoder(...)` returns `emb` [B,64]; heads are separate modules.
**Loss:** MSE on ln(latency_s). **Training:** AdamW lr 1e-3, weight_decay 1e-4, batch 64, max 100 epochs, early stop patience 10 on val median Q-error, grad clip 1.0.
**Artifacts:** `data/models/fold{f}/li2024/seed{s}/{model.pt,w2v.model,data_ae.pt,meta.json}`.

## 3. uncertainty_model
Deep ensemble of M=5 (seeds 2026..2030). Each member = same encoder + quantile head `Linear(64,3)` → (m, d_lo, d_hi):
`q50 = m`, `q05 = m - softplus(d_lo)`, `q95 = m + softplus(d_hi)` (no crossing).
**Loss:** mean pinball over τ ∈ {0.05,0.50,0.95}: `L_τ(y,q) = max(τ(y-q), (τ-1)(y-q))`. Same optimizer; early stop on val pinball.
**Aggregation:** average each quantile over members (log space). `epistemic_std` = std of q50.
**Conformal (CQR)** (`conformal.py`), on the source validation templates:
`E_i = max(q05_i - y_i, y_i - q95_i)`; n = count; `Qhat` = the ⌈0.9(n+1)⌉-th smallest E (if that exceeds n, use max E and set `guarantee=false`). `lower = exp(q05 - Qhat)`, `median = exp(q50)`, `upper = exp(q95 + Qhat)`.
Test templates differ from calibration templates and plans of one query are correlated, so exchangeability does not strictly hold. Report **empirical** coverage; never claim a guarantee.
`ensemble_raw` = before CQR; `ensemble_cqr` = after.
**Inference output (JSON per plan):**
`{"query_uid","plan_id","lower_s","median_s","upper_s","epistemic_std","method"}`

## 4. few_shot_adapter
**Input:** frozen source ensemble, K calibration queries with all their candidate runs on target (median latency per plan).
Encoder weights, word2vec and data autoencoder stay frozen.

**A. `few_shot_affine` (primary).** Fit `y = a + b·q50` by ridge toward identity:
`min Σ_i w_i (y_i - a - b·q50_i)² + λ_a a² + λ_b (b-1)²`, `w_i` = 1/(plans of that query), λ_a=0.1, λ_b=5.0 (closed form).
New quantiles: `q50' = a + b·q50`, `q05' = q50' - (q50-q05)`, `q95' = q50' + (q95-q50)`.

**B. `few_shot_head`.** Per member, fine-tune only the quantile head: pinball + L2-SP 1e-2·‖θ-θ_source‖², Adam 1e-3, 100 steps, full batch. No early stopping on test data.

**Interval recalibration (both):** leave-one-query-out over the K queries: refit without query k, compute E for its plans, take the max per query (K scores). K=10 or 20: `Qhat_T` = ⌈0.9(K+1)⌉-th smallest. K=5: that index exceeds K, so `Qhat_T = max(Qhat_source, max score)` and `guarantee=false`.
**K=0** = `zero_shot`: source model and source `Qhat`, target `res` vector.
**`target_only`:** ensemble trained from scratch on all target train and val templates of the fold, CQR on target val.
**Cost logging:** `calib_collect_s` (execution time spent on the K queries) and `adapt_time_s`.
**Output:** `data/models/fold{f}/adapted/{method}_{dataset}_K{K}_r{rep}.pt` with `{a,b|head_state,qhat,guarantee,calib_query_uids}`.

## 5. risk_averse_selector
**Input:** candidate predictions for one query. **Output:**
`{"query_uid","chosen_plan_id","rule","lower_s","median_s","upper_s","default_plan_id","inference_ms"}`
- `rule=upper`: argmin `upper_s`. `rule=median`: argmin `median_s` (ablation). Ties: default plan first, then lexicographic `plan_id`.
- Re-apply that plan's hint set, assert the new `plan_id` matches, then execute.
- Upper bounds are per plan; this is a risk heuristic, not a bound on workload latency.

## 6. leap_comparator (`method=leap_style`)
Inspired by LEAP (Ye et al., PVLDB 18(3)), which picks plans by pairwise comparison without cost estimates. Only the comparison idea is reproduced; its progressive enumeration is not, so all methods share one candidate set.
- Encoder as in 2.2 (own weights). Score `g(emb)` = MLP 64-64-1; lower is faster.
- Pairs of plans of the same query whose latencies differ by >5%. Loss `BCE(sigmoid(g(i)-g(j)), 1[t_i>t_j])`.
- Choose argmin g. Target adaptation for fairness: fine-tune `g` only on pairs from the same K queries (same steps and L2-SP as 4B).
- Before writing the paper, read the LEAP paper and its repository (github.com/HuashiSCNU0303/LEAP) and list differences in `docs/deviations.md`.

## 7. metrics
- `qerror = max(p/t, t/p)`, p and t floored at 0.001 s. Median, P90, P99 (numpy linear interpolation).
- Also RE, MSE, Pearson COR, R² in seconds (the metrics the predecessor paper reports).
- `coverage = mean(lower ≤ t ≤ upper)`; also mean width of ln(upper/lower).
- Workload total = sum over variant-0 test queries of median measured latency + selection overhead. p95 = 95th percentile of per-query values.
- Regression: `latency > 1.10 × default` **and** `latency - default > 1.0 s`.
