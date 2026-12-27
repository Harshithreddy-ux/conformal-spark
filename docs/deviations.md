# docs/deviations.md — Approved and Pending Deviations

| ID | Deviation | Reason | Status | Guide Approval |
|---|---|---|---|---|
| D1 | TPC data from DuckDB's tpch/tpcds generators | Reproducible; fallback is the official dbgen/dsdgen kits | Pending | — |
| D2 | JOB at 50% and 100% by movie-key sampling | IMDB has no scale factor | Pending | — |
| D3 | Literal-perturbed query variants for training | 22 TPC-H templates are too few. End-to-end totals use variant 0 only | Pending | — |
| D4 | Candidate plans from hints and confs | Spark's planner does not return alternative physical plans to the user | Pending | — |
| D5 | Log-runtime target | Stabilizes training across four orders of magnitude | Pending | — |
| D6 | LEAP-style is reported on latency and pairwise accuracy, not Q-error or coverage | It ranks plans and predicts no runtime | Pending | — |
