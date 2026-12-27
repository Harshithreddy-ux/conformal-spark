# PROJECT_SPEC.md: BD-04 Uncertainty-Aware Learned Cost Model with Few-Shot Hardware Adaptation

Read order: this file → `ARCHITECTURE.md` → `DATA_AND_SCHEMAS.md` → `ENV_AND_HW_SETUP.md` → `ANTIGRAVITY_TASKS.md` → `LIVE_DEMO_SPEC.md`.

## 1. Goal
Extend Li et al. (2024), *Information Sciences* 670:120650, DOI 10.1016/j.ins.2024.120650, with:
1. 90% prediction intervals (quantile deep ensemble + conformal calibration).
2. Adaptation from hardware `source` to hardware `target` using K ∈ {5,10,20} queries.
3. Risk-averse selection (minimum upper bound) among plans that Spark Catalyst itself produces.

Not in scope: a new optimizer, custom join enumeration, custom physical operators.

## 2. Provenance of the base model (read before Phase 2)
The specification of the base model comes from the authors' 2022 conference predecessor (RAAL, "A Resource-Aware Deep Cost Model for Big Data Query Processing", ICDE) plus the abstract and introduction excerpts of the 2024 article (DRAL). The full 2024 text was **not** read.
- Items tagged `[VERIFY-2024]` must be checked by a human against the 2024 PDF.
- Record each check in `docs/paper_verification.md` as: item, paper section, what the paper says, code change made.
- That file must also quote-check the limitations and future-work statements (course rule). Do not claim the paper states a limitation until a human has confirmed it.
- RAAL already takes resource allocation as input and reports stable accuracy across executor memory sizes. The claimed gap is therefore: no prediction uncertainty, and no evaluated low-cost transfer to **different hardware** (storage, CPU, network). Word the paper this way unless the 2024 text supports more.

## 3. Repository tree
```
bd04/
├── pyproject.toml   requirements.lock   Makefile   README.md
├── configs/
│   ├── hw_source.yaml  hw_target.yaml  features.yaml  hintsets.yaml
│   ├── workloads.yaml  model.yaml      experiments.yaml
├── docker/  Dockerfile  docker-compose.yml
├── scripts/
│   ├── gen_tpc.py  get_job.sh  sample_job.py  load_tables.py
│   ├── fetch_queries.sh  make_variants.py  make_splits.py
│   └── collect.sh  check_csv_schema.py
├── src/bd04/
│   ├── common/            config.py ids.py seed.py spark_session.py io.py
│   ├── plan_extractor/    candidates.py parse.py runner.py __main__.py
│   ├── base_model/        features.py word2vec.py data_stats.py model.py train.py
│   ├── uncertainty_model/ model.py losses.py conformal.py train.py
│   ├── few_shot_adapter/  adapter.py
│   ├── risk_averse_selector/ selector.py
│   ├── leap_comparator/   model.py train.py
│   └── metrics/           qerror.py coverage.py latency.py stats_tests.py
├── experiments/  exp1_base_reproduction.py  exp2_uncertainty_calibration.py
│                 exp3_few_shot_adaptation.py exp4_end_to_end_latency.py
│                 exp5_ablation_and_significance.py
├── results/csv/     results/figures/
├── demo/  app.py  cli.py
├── tests/
├── docs/  paper_verification.md  deviations.md
└── data/  (gitignored) raw/ parquet/ queries/ processed/ models/
```

## 4. Pinned stack
| Component | Version |
|---|---|
| OS | Ubuntu 22.04 (host and containers) |
| Python | 3.10 |
| Java | OpenJDK 17 |
| Apache Spark / PySpark | 3.5.3, Scala 2.12 |
| torch | 2.4.1 |
| numpy / pandas / pyarrow | 1.26.4 / 2.2.2 / 17.0.0 |
| scipy / statsmodels / scikit-learn | 1.13.1 / 0.14.2 / 1.5.1 |
| gensim | 4.3.3 |
| duckdb | 1.1.3 |
| sqlglot | 25.20.1 |
| pyyaml / streamlit / matplotlib / pytest | 6.0.2 / 1.38.0 / 3.9.2 / 8.3.2 |

No Scala code is written. If a pin fails to resolve, stop and report it; do not silently upgrade. Commit `requirements.lock` (`pip freeze`).

## 5. Guardrails for Antigravity
**Never**
- Mock, synthesize, interpolate or hand-edit a runtime that enters `data/processed/` or `results/csv/`. Synthetic data is allowed only in `tests/fixtures/` and every such row has `is_fixture=true`.
- Change benchmark data, Spark major/minor version, baselines or metric formulas without a row in `docs/deviations.md` marked approved by the project guide.
- Fit word2vec, normalizers, models or conformal offsets on test-fold templates.
- Tune anything using target test results.
- Drop timeouts or failures. Keep the row with `status`.
- Report `local[*]` runs as experimental results. `run_mode` must be `docker` or `cluster`.
- Call the Docker profiles "two physical clusters". Call them "resource-constrained hardware profiles".
- Publish the repository before the course allows it (no sharing with other teams).

**Always**
- Read constants from `configs/`; no literals for paths, seeds or hyperparameters.
- Write CSVs with the exact columns of `DATA_AND_SCHEMAS.md`, in that order.
- Seed `random`, `numpy`, `torch` from `experiments.yaml:seed` (default 2026).
- Make collection resumable: skip `run_key`s already logged.
- Stop and report when a verification command fails; do not weaken the test.

## 6. Naming
- `snake_case` files, functions, columns, config keys. `PascalCase` classes.
- Time columns end `_s` or `_ms`; sizes end `_gb` or `_bytes`.
- `dataset` ∈ {tpch, tpcds, job}. `sf` ∈ {1,10} for TPC; {50,100} (percent of movies) for job.
- `hw_id` ∈ {source, target}. `alloc_id` ∈ {S1,S2,S3,T1}.
- `query_uid = {dataset}-sf{sf}-{query_id}-v{variant}`
- `split_group = {dataset}:{template_id}` (identical across scale factors and variants)
- `plan_id` = first 12 hex chars of SHA-1 of the normalized physical plan.
- `method` ∈ {catalyst_aqe, li2024, ensemble_raw, ensemble_cqr, leap_style, zero_shot, few_shot_affine, few_shot_head, target_only}

## 7. Deviations needing guide approval (pre-fill `docs/deviations.md`)
| ID | Deviation | Reason |
|---|---|---|
| D1 | TPC data from DuckDB's tpch/tpcds generators | Reproducible; fallback is the official dbgen/dsdgen kits |
| D2 | JOB at 50% and 100% by movie-key sampling | IMDB has no scale factor |
| D3 | Literal-perturbed query variants for training | 22 TPC-H templates are too few. End-to-end totals use variant 0 only |
| D4 | Candidate plans from hints and confs | Spark's planner does not return alternative physical plans to the user |
| D5 | Log-runtime target | Stabilizes training across four orders of magnitude |
| D6 | LEAP-style is reported on latency and pairwise accuracy, not Q-error or coverage | It ranks plans and predicts no runtime |
