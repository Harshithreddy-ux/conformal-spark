# DATA_AND_SCHEMAS.md

## 1. Data generation
| Dataset | sf values | Source |
|---|---|---|
| tpch | 1, 10 | DuckDB `CALL dbgen(sf=..)` → Parquet |
| tpcds | 1, 10 | DuckDB `CALL dsdgen(sf=..)` → Parquet |
| job | 100, 50 | IMDB CSV dump of JOB; 50 = keep movies with `crc32(title.id) % 2 == 0` |

Paths: `data/parquet/{dataset}/sf{sf}/{table}/`.
JOB sampling: filter `title`; semi-join every table with `movie_id` to it; semi-join `movie_link.linked_movie_id` too; `person_info`, `name`, `aka_name`, `company_name`, `keyword` and type tables stay whole. Log row counts to `data/parquet/manifest.csv` (`dataset,sf,table,rows,bytes`).

Queries: TPC-H and TPC-DS from the Apache Spark repository tag `v3.5.3`, `sql/core/src/test/resources/{tpch,tpcds}/`; JOB from github.com/gregrahn/join-order-benchmark.

## 2. Variants (`scripts/make_variants.py`)
- v0 = original text.
- TPC-H v1..v4, TPC-DS v1, JOB none.
- Perturb only literals in comparisons in WHERE: dates shift uniform ±180 days; numbers × U(0.8,1.2), integers stay integers; BETWEEN keeps low ≤ high. Strings unchanged.
- Seed = sha1(global_seed, query_id, variant). A variant with no perturbable literal is not created.
- `template_id`: TPC = query number (a/b parts share it); JOB = leading number (`17a` → 17).

## 3. Splitting protocol (`scripts/make_splits.py`)
Unit = `split_group`. 5 folds per dataset, seeded shuffle of templates.
For fold f: **test** = fold f; **calib_pool** = fold (f+1)%5; of the other three folds, 15% of templates (min 2) = **val**, the rest = **train**.

| Role | hw | Used for |
|---|---|---|
| train | source | model, word2vec, autoencoder fitting |
| val | source | early stopping, source conformal |
| calib_pool | target | K-shot adaptation only |
| test | source and target | evaluation only |
| train, val | target | `target_only` baseline only |

- K is **per dataset**, pooled over both scale factors, drawn from that dataset's calib_pool.
- 5 repeats (`rep` 0..4). Each repeat makes one seeded ordering, round-robin over templates; K=5 ⊂ K=10 ⊂ K=20.
- If a pool has fewer than 20 queries, fail loudly.
- `tests/test_splits.py` asserts: no `split_group` in two roles in a fold; every template is test exactly once; nesting of K.

Output `data/processed/splits.csv`: `fold,dataset,split_group,query_uid,role,calib_rep,calib_rank` (`calib_rank` 1..20 or empty; calib rows repeat per `calib_rep`).

The data autoencoder uses table statistics only, never query runtimes.

## 4. Intermediate stores
**`data/processed/plans.jsonl`**, one object per (query_uid, plan_id, hw_id, alloc_id):
`query_uid, dataset, sf, query_id, template_id, variant, plan_id, hintset_aliases[], is_default, hw_id, alloc_id, resources{12 keys of res}, nodes[{idx,op,text,children[],est_rows,est_bytes,tables[]}]`

**`data/processed/runs.parquet`**, one row per execution:
`run_key, query_uid, plan_id, hw_id, alloc_id, run_idx, latency_s, planning_ms, status, final_plan_id, aqe_changed_plan, run_mode, spark_version, started_at_utc`

Label = median `latency_s` of the 3 runs per (query_uid, plan_id, hw_id, alloc_id). Timeout labels are lower bounds; they are used as 300 s and counted in `n_timeout`.

## 5. Result CSVs (`results/csv/`)
UTF-8, comma, header row, exact column order. All five start with:
`run_id,timestamp_utc,git_sha,seed,fold,run_mode`

**exp1_base_reproduction.csv** (one row per test plan, source and target):
`...,method,dataset,sf,split_group,query_uid,plan_id,hw_id,alloc_id,actual_s,pred_s,q_error,abs_rel_error,status`

**exp2_uncertainty_calibration.csv** (one row per test plan per method; `li2024`, `ensemble_raw`, `ensemble_cqr`):
`...,method,dataset,sf,split_group,query_uid,plan_id,hw_id,alloc_id,actual_s,lower_s,median_s,upper_s,q_error,covered,log_width,epistemic_std,guarantee,status`
(`li2024` leaves lower/upper/covered/log_width/epistemic_std/guarantee empty.)

**exp3_few_shot_adaptation.csv** (one row per test plan on target per method, K, rep):
`...,method,K,rep,dataset,sf,split_group,query_uid,plan_id,actual_s,lower_s,median_s,upper_s,q_error,covered,guarantee,calib_collect_s,adapt_time_s,status`
Methods: `li2024` (K=0), `zero_shot` (K=0), `few_shot_affine`, `few_shot_head`, `target_only` (`K=-1`, meaning all target train data; its collection cost goes in `calib_collect_s`).

**exp4_end_to_end_latency.csv** (one row per execution):
`...,method,rule,K,rep,hw_id,alloc_id,dataset,sf,split_group,query_uid,chosen_plan_id,default_plan_id,run_idx,latency_s,selection_ms,total_s,default_median_s,is_regression,status`
`total_s = latency_s + selection_ms/1000`; `selection_ms` includes candidate planning and inference, and is 0 for `catalyst_aqe`.
`default_median_s` and `is_regression` are filled by a post-pass on the per-query median.

**exp5_ablation_and_significance.csv** (long format; `row_type` = `ablation` or `test`):
`...,row_type,comparison,method_a,method_b,rule_a,rule_b,K_a,K_b,dataset,hw_id,metric,value_a,value_b,diff,ci_low,ci_high,n_pairs,test_name,statistic,p_value,p_holm,effect_size`
For summaries over all folds, `fold=-1`.

Every CSV has a sibling `<name>.meta.json`: config hashes, input file hashes, command line. `scripts/check_csv_schema.py <csv>` validates header, types and non-empty required fields.

## 6. Significance protocol
- Pairing unit = template (`split_group`): median over scale factors, variants, plans, reps and runs of ln(q_error) or ln(latency). All five folds give n = 22 (TPC-H), 99 (TPC-DS), 33 (JOB).
- Wilcoxon signed-rank (two-sided, `zero_method="wilcox"`), effect size = matched-pairs rank-biserial, 95% CI of the median difference by 10,000 paired bootstraps over templates.
- Coverage: plans of one query are dependent, so report a template-bootstrap CI of the coverage difference and no per-plan test.
- Holm correction within each metric and dataset family (`statsmodels.stats.multitest.multipletests`).
- Run on all three datasets (requirement: at least two).
