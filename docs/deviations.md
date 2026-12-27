# docs/deviations.md — Approved and Pending Deviations

| ID | Deviation | Reason | Status | Guide Approval |
|---|---|---|---|---|
| D1 | TPC data from DuckDB's tpch/tpcds generators | Reproducible; fallback is the official dbgen/dsdgen kits | Pending | — |
| D2 | JOB at 50% and 100% by movie-key sampling | IMDB has no scale factor | Pending | — |
| D3 | Literal-perturbed query variants for training | 22 TPC-H templates are too few. End-to-end totals use variant 0 only | Pending | — |
| D4 | Candidate plans from hints and confs | Spark's planner does not return alternative physical plans to the user | Pending | — |
| D5 | Log-runtime target | Stabilizes training across four orders of magnitude | Pending | — |
| D6 | LEAP-style is reported on latency and pairwise accuracy, not Q-error or coverage | It ranks plans and predicts no runtime | Pending | — |

## Temporary Dev Profiles (`S1_dev` / `T1_dev`)
- Added `S1_dev` (`2×1.5 GB`, `2` cores) in `configs/hw_source.yaml` and `T1_dev` (`2×1 GB`, `1` core) in `configs/hw_target.yaml` for laptop smoke testing inside the 7.6 GiB WSL2 limit.
- Original experimental allocations (`S1`, `S2`, `S3`, `T1`) remain untouched; dev profiles are **not** used for final paper results.
