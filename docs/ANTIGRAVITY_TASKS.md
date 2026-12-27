# ANTIGRAVITY_TASKS.md
Do tasks in order. A task is done only when its **Verify** command meets **Pass**. Commit after each task (`T<id>: summary`). Test files named in Verify are part of the task. On failure, fix or stop and report; never weaken a test. Unit tests use `tests/fixtures/` and need no full datasets.

## Phase 1: Setup and plan extraction
- [ ] **T1.1 Scaffold.** Files: tree of `PROJECT_SPEC.md §3`, `pyproject.toml`, `Makefile`, `common/{config,ids,seed,io}.py`, all `configs/*.yaml`, `docs/deviations.md` (D1–D6). `config.load()` rejects unknown or missing keys.
  Verify: `pip install -e ".[dev]" && pytest tests/test_config.py tests/test_ids.py -q` · Pass: exit 0; all seven YAML files load.
- [ ] **T1.2 Spark cluster.** Files: `docker/*`, `common/spark_session.py`, `common/config.py --emit-env`.
  Verify: `make up HW=source ALLOC=S1 && python -m bd04.common.spark_session --smoke --hw configs/hw_source.yaml --alloc S1` · Pass: prints Spark 3.5.3, 2 executors, 4 cores each. Repeat for target T1.
- [ ] **T1.3 Data.** Files: `gen_tpc.py`, `get_job.sh`, `sample_job.py`, `load_tables.py`.
  Verify: run `ENV_AND_HW_SETUP.md §4` for SF1 and JOB, then `pytest tests/test_data_manifest.py -q` · Pass: 8 TPC-H, 24 TPC-DS, 21 JOB tables; TPC-H SF1 `lineitem` = 6,001,215 rows; JOB-50 has no orphan `movie_id`.
- [ ] **T1.4 Queries, variants, splits.** Files: `fetch_queries.sh`, `make_variants.py`, `make_splits.py`.
  Verify: `python scripts/make_splits.py && pytest tests/test_variants.py tests/test_splits.py -q` · Pass: leakage, coverage and nesting assertions hold; every calib pool ≥20.
- [ ] **T1.5 Candidates and parser.** Files: `plan_extractor/{candidates,parse,__main__}.py`.
  Verify: `python -m bd04.plan_extractor --dataset tpch --sf 1 --hw configs/hw_source.yaml --alloc S1 --queries q3,q5 --dry-run && pytest tests/test_candidates.py -q` · Pass: each query has ≥2 distinct `plan_id`s; H3 plans contain `SortMergeJoin`; H1 plans contain no `BroadcastHashJoin`; same query gives same `plan_id` twice.
- [ ] **T1.6 Runner and resume.** Files: `plan_extractor/runner.py`, `scripts/collect.sh`.
  Verify: `bash scripts/collect.sh --pilot && bash scripts/collect.sh --pilot && pytest tests/test_runs.py -q` · Pass: second run adds 0 rows; no duplicate `run_key`; a forced 1 s timeout yields `status=timeout`.
- [ ] **T1.7 Hardware validation and full collection (long, resumable).** Run `fio`, the pilot on both profiles, update the budget, then collect.
  Verify: `python -m bd04.plan_extractor --audit` · Pass: every split row has runs on its required hw; source/target median latency ratio on the pilot is reported (if <1.3, stop: profiles are too similar).

## Phase 2: Base model
- [ ] **T2.1 Features.** Files: `base_model/{features,word2vec,data_stats}.py`.
  Verify: `pytest tests/test_features.py -q` · Pass: shapes match `ARCHITECTURE.md §2.1`; word2vec vocabulary built from train only; oversize plan raises.
- [ ] **T2.2 Model and training.** Files: `base_model/{model,train}.py`.
  Verify: `python -m bd04.base_model.train --fold 0 --fixture --overfit 32` · Pass: training median Q-error < 1.10.
- [ ] **T2.3 exp1.** Files: `experiments/exp1_base_reproduction.py`, `metrics/qerror.py`.
  Verify: `python experiments/exp1_base_reproduction.py --folds 0 1 2 3 4 && python scripts/check_csv_schema.py results/csv/exp1_base_reproduction.csv` · Pass: schema OK; report printed with median/P90/P99, RE, MSE, COR, R².
- [ ] **T2.4 Paper check (HUMAN).** Fill `docs/paper_verification.md` from the 2024 PDF; resolve every `[VERIFY-2024]`; copy its published metrics into `experiments.yaml:paper_reference` (null until then). Compare like with like only: dataset, hardware and query set differ, so report the gap, do not tune to match it. If code changes, rerun T2.1–T2.3.
  Verify: `pytest tests/test_paper_check.py -q` · Pass: no unresolved item.

## Phase 3: Uncertainty model
- [ ] **T3.1 Heads and pinball.** Files: `uncertainty_model/{model,losses,train}.py`.
  Verify: `pytest tests/test_uncertainty.py -q` · Pass: q05≤q50≤q95 for random inputs; pinball matches hand values.
- [ ] **T3.2 CQR.** Files: `uncertainty_model/conformal.py`, `metrics/coverage.py`.
  Verify: `pytest tests/test_conformal.py -q` · Pass: on 10,000 exchangeable synthetic points coverage ∈ [0.88,0.92]; n=5 returns `guarantee=false`.
- [ ] **T3.3 exp2.** Verify: `python experiments/exp2_uncertainty_calibration.py --folds 0 1 2 3 4 && python scripts/check_csv_schema.py results/csv/exp2_uncertainty_calibration.csv` · Pass: schema OK; coverage printed per dataset and method. Coverage outside 85–95% is a finding to report, not a reason to tune on test.

## Phase 4: Few-shot adaptation
- [ ] **T4.1 Adapter.** Files: `few_shot_adapter/adapter.py`. CLI: `python -m bd04.few_shot_adapter --fold 0 --dataset tpch --method few_shot_affine --k 10 --rep 0`.
  Verify: `pytest tests/test_adapter.py -q` · Pass: recovers known a,b (±0.05) on 200 synthetic points with λ=0; encoder weights byte-identical before and after; only calib_pool IDs are read.
- [ ] **T4.2 exp3.** Includes `target_only`.
  Verify: `python experiments/exp3_few_shot_adaptation.py --folds 0 1 2 3 4 --ks 0 5 10 20 --reps 5 && python scripts/check_csv_schema.py results/csv/exp3_few_shot_adaptation.csv` · Pass: all method×K×dataset cells present; Q-error-vs-K figure in `results/figures/`. Improvement with K is not a pass condition.

## Phase 5: Selector, experiments, statistics, demo
- [ ] **T5.1 Selector.** Verify: `pytest tests/test_selector.py -q` · Pass: fixture where median and upper rules pick different plans; tie goes to default.
- [ ] **T5.2 LEAP-style.** Files: `leap_comparator/{model,train}.py`.
  Verify: `python -m bd04.leap_comparator.train --fold 0 && pytest tests/test_leap.py -q` · Pass: antisymmetric preference; val pairwise accuracy logged.
- [ ] **T5.3 exp4.** Real executions on variant-0 test queries, both profiles; 3 runs each; methods interleaved in random order; same candidate set for all. Methods: `catalyst_aqe`, `li2024`, `ensemble_cqr` (source), `zero_shot`, `few_shot_affine` (rules upper and median, K=10), `few_shot_affine` upper K=5 and K=20, `target_only`, `leap_style`; rep 0. Cache actual latency only for identical (query, plan) within the same sweep.
  Verify: `python experiments/exp4_end_to_end_latency.py --dry-run` then without flag, then `python scripts/check_csv_schema.py results/csv/exp4_end_to_end_latency.csv` · Pass: dry run prints execution count; every test query has every method; `status` preserved.
- [ ] **T5.4 exp5.** Files: `experiments/exp5_ablation_and_significance.py`, `metrics/{latency,stats_tests}.py`. Ablations: K∈{0,5,10,20} (Q-error, coverage from exp3; latency from exp4); median vs upper (exp4). Tests: few_shot_affine vs zero_shot; vs target_only; ensemble_cqr vs li2024; upper vs median; upper vs catalyst_aqe.
  Verify: `pytest tests/test_stats.py -q && python experiments/exp5_ablation_and_significance.py && python scripts/check_csv_schema.py results/csv/exp5_ablation_and_significance.csv` · Pass: n_pairs = template counts (22/99/33) or a logged reason; `p_holm ≥ p_value`.
- [ ] **T5.5 Demo.** Per `LIVE_DEMO_SPEC.md`.
  Verify: `python demo/cli.py --query tpch-sf1-q3-v0 --k 10 --replay && pytest tests/test_demo.py -q` · Pass: table shows candidates, intervals, chosen and default.
- [ ] **T5.6 Reproducibility.** Files: `README.md`, `Makefile` targets `data collect train exp1..exp5 demo test`.
  Verify: fresh clone → `make test` · Pass: all green; README states limitations and deviations.
