# BD-04 v3 Follow-Up Plan (Pre-Registered Before Running)

**Status:** Follow-up work (post-v2). Existing `results/csv/` (v1 `a106373`) and `results/csv/v2/` remain **completely untouched**. All new CSVs go to **`results/csv/v3/`**.

> **Honesty & Leakage Disclosure:** We have already seen the v2 test results (`S1_dev` and `T1_slow` TPC-H SF1). Every new hyperparameter, threshold, conformal variant, and adapter setting in v3 is chosen **strictly on train/validation folds only** and locked here **before** running any v3 script. All v3 results are labeled as **follow-up work** (not confirmatory pre-study predictions). No data are mocked, hand-edited, or dropped based on outcomes; worse results will be reported alongside better ones.

---

## Item 1 — Fair `target_only` Comparator
- **Why v2 was unfair:** In v2, `target_only` (`K=-1`) trained only on `calib_pool` (20–25 target queries per fold), whereas `source`-based methods trained on the full `train` split (50–55 queries per fold).
- **v3 design:** Train `target_only_fair` (`M=5` quantile ensemble + split CQR, exact same architecture, `max_epochs=100`, `patience=10`, `Dropout(0.1)`, `lr=1e-3`, seeds `2026..2030`) on **ALL target `train` templates** with target `val` for early stopping and CQR calibration, evaluated on the exact same held-out target `test` queries (`splits_sf1.csv`, 5 template-grouped folds).
- Keep v2's `target_only` (`calib_pool` only) labeled `target_only_calib` for direct apples-to-apples comparison.
- Re-run paired Wilcoxon + Holm-Bonferroni (`n_pairs = 22` templates) comparing `few_shot_affine` / `few_shot_head` / `zero_shot` / `target_only_fair`.
- **Output:** `results/csv/v3/exp3_fair_target_only.csv`, `results/csv/v3/exp5_v3_comparisons.csv`.

---

## Item 2 — Patel-Style Adapter (`arXiv:2611.05892`, full text read)
- **Method from Patel (2026):** Fit residual log-errors $e_i = \ln y_B(q_i) - f_A(x(q_i))$ on $k$ target calibration queries with:
  1. `affine+parallel` line: $c(x) = a + b \cdot f_A(x) + \pi(x)(a' + b' \cdot f_A(x))$, ridge-regularized (unpenalized intercept $a$, $\lambda$ chosen by leave-one-out CV over 45 log-spaced values in $[10^{-6}, 10^{5}]$). Per Patel (2026), include $a'$ only when both plan classes appear in $k$, and $b'$ only when each class has $\ge 2$ queries.
  2. Spark analogue of $\pi(x)$: because `plans_v2.jsonl` omits `Exchange` nodes (`0/420`), we set $\pi(x) = 1$ iff the physical plan contains a shuffle join (`SortMergeJoin` or `ShuffledHashJoin`) (`269/420` source plans = 64%), else $0$ (`151/420` = 36%).
  3. Per-template offset: add the mean residual $\bar{r}_\tau$ from the `affine+parallel` line for every template $\tau$ present in the $k$ calibration queries. Unseen templates fall back to the `affine+parallel` line alone (and we also compare against global `few_shot_affine`).
- **Our addition (explicitly labeled):** Patel (2026) outputs point estimates only. We wrap the adapted predictions with **leave-one-query-out (LOQO) conformal intervals** (same 90% target and small-$n$ fallback rule when $\lceil 0.9(k+1) \rceil > k$).
- **Two separate protocols evaluated on the exact same held-out target test queries:**
  1. **Seen-template protocol (`leave-one-variant-out`, 5 folds `v = 0..4`):** For fold `v`, test on variant `v` of all 22 TPC-H templates (`22` queries/fold = `110` unique queries total). Source model = `data/models_v2`? **NO** — to prevent leakage from `v` being in `models_v2` training folds, train a clean `M=5` source ensemble on `S1_dev` variants `{0..4} \ {v}` (using 1 held-out variant or 20% internal val for early stopping/CQR — wait: for speed & zero leakage, split the 4 non-test variants as 3 train variants + 1 val variant per fold: e.g., fold `v` has `test = v`, `val = (v+1)%5`, `train = remaining 3`). Calibration queries are drawn strictly from `target` `train` variants using **round-robin** selection (`K = 5, 10, 22, 44`, `5` random template/query orders `rep = 0..4`). Compare `patel_template_corr`, `patel_affine_parallel`, `few_shot_affine`, `few_shot_head`, `zero_shot`, and `target_only_seen` (trained on all 3 target train variants!) on the **exact same test queries**.
  2. **Unseen-template protocol (`splits_sf1.csv`, 5 template-grouped folds):** Compare `patel_affine_parallel` (fallback, since test templates have 0 calibration queries), `few_shot_affine`, `few_shot_head`, `zero_shot`, and `target_only_fair` at `K = 5, 10, 20` (`rep = 0..4`).
- **Output:** `results/csv/v3/patel_seen_template.csv`, `results/csv/v3/patel_seen_summary.csv`, `results/csv/v3/patel_unseen_template.csv`, `results/csv/v3/patel_unseen_summary.csv`.

---

## Item 3 — Offline Planning-Overhead Gating Simulation
- **STRICT LABEL:** **OFFLINE SIMULATION ONLY — NOT a live Spark run.** Uses recorded `results/csv/v2/exp4_end_to_end_latency.csv` and `results/csv/v2/exp2_uncertainty_calibration.csv`.
- **Gate rule:** Given a query's **predicted** default-plan latency $\hat{y}_{\text{default}}$ (never actual test runtime!), if $\hat{y}_{\text{default}} < \tau$, skip candidate enumeration and execute `catalyst_aqe` (`default` plan) directly, incurring only `gate_inf_ms` (measured single-plan model inference time, approximated conservatively as `20 ms` / `0.020 s` per query — we also report sensitivity at `5 ms` and `50 ms`). Otherwise, enumerate candidates and run the learned selector (`total_s` from recorded live `exp4`).
- **Validation-only threshold selection:** For each fold `f` (`splits_sf1.csv`), choose $\tau_f$ from a fixed grid `[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e9]` seconds by minimizing **net `total_s` on the `val` fold** (no test peeking!). Apply $\tau_f$ out-of-fold to the held-out test queries in `v0`.
- Report: `exec_sum_s`, `total_sum_s`, `% gated (skipped)`, `p95_total_s`, `n_regressions`, `n_failed`, and comparison vs `catalyst_aqe` and ungated `few_shot_affine:upper:K10` / `li2024:median:K0`.
- **Output:** `results/csv/v3/exp4_offline_gate_sim.csv`, `results/csv/v3/exp4_offline_gate_summary.csv`.

---

## Item 4 — Short Related Work Table (`docs/RELATED_WORK.md`)
- Covers: Base paper (Li et al., 2024 — vol. **670**, not 674), Patel (2026, `arXiv:2611.05892`), LEAP (Ye et al., 2024, *PVLDB* 18(3):675–687), and up to 5 closest papers from `docs/Big_data_project_literature_review.pdf` that we **actually open** in full/abstract (`full text read` / `abstract only` / `not opened` labeled explicitly).

---

## Item 5 — Claim Audit & Fixes
- Remove/fix any unsupported claims across `README.md`, `docs/final_report.md`, and `docs/slides_15min.html` (no extra repo polishing). Keep `v1`/`v2` CSVs untouched.

---

## Items 6–8 (Exception: New Spark Runs After Items 1–5 Are Committed; Hard Cap = 2.5 Hours)
- **Item 6 — TPC-DS SF1 subset (`26/101` completed `v0` queries):**
  - Exact 26 queries already collected on `S1_dev` (`data/processed/tpcds_sf1_runs.parquet`): `q1,q10,q11,q12,q13,q14a,q14b,q15,q16,q17,q18,q19,q2,q20,q21,q22,q23a,q23b,q24a,q24b,q25,q26,q27,q28,q29,q3`.
  - Run these **exact 26 queries** on **`T1_slow`** (`timeout_s = 120`), no query dropping.
  - Evaluate **zero-shot** and **few-shot** (`few_shot_affine` and `patel_affine_parallel`), **splitting by template** (5-fold template-grouped split over the 26 templates). Label as **`subset: 26/101 v0 queries`**. Count failures and timeouts.
- **Item 7 — JOB (IMDB) unseen-workload subset (`10` seeded random queries, BEFORE seeing any runtime):**
  - Random draw (`random.Random(2026).sample(sorted(job_113), 10)`):
    **`13d, 14b, 17d, 1c, 27b, 27c, 30a, 31a, 32a, 9b`**
  - Download from working official mirror `https://event.cwi.nl/da/job/imdb.tgz`, convert to Parquet (`sf=100` full IMDB; fall back to `sf=50` only if disk/RAM blocks and record why), load into Hive, run on **`S1_dev` and `T1_slow`** (`timeout_s = 120`).
  - Evaluate our TPC-H-trained source model (`data/models_v2`) as an **unseen-workload test** (`subset: 10/113 queries`). Count failures and timeouts.
- **Hard 2.5-hour wall-clock limit** for Items 6 + 7 combined. If time hits 2.5 h, stop cleanly, keep everything finished, and report exact counts.
- **Item 8 — TPC-H SF10:** Report the existing 3-query `S1_dev` pilot only (no new SF10 run).
