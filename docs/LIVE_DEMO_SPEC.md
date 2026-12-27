# LIVE_DEMO_SPEC.md

## Modes
- **replay** (default): shows stored predictions and measured latencies from `results/csv/exp4_end_to_end_latency.csv` and `data/processed/`. Banner: "REPLAY: recorded <timestamp>".
- **live**: plans and executes on the running target T1 cluster. Banner: "LIVE".
If a live run fails or times out, show the error and offer replay. Never present replayed numbers as live.

## CLI
`python demo/cli.py --query <query_uid> [--sql-file f.sql --dataset job --sf 50] --k {0,5,10,20} --rule {upper,median} [--live|--replay] [--fold auto]`
`--fold auto` selects the fold where the query's template is **test**. Custom SQL is live only and labelled "no recorded ground truth".

Output columns: `plan_id | hint sets | joins (BHJ/SMJ/SHJ) | lower_s | median_s | upper_s | chosen | default | actual_s`
Footer: speed-up = default actual / chosen actual; selection overhead ms.

## Streamlit (`streamlit run demo/app.py`)
- Sidebar: query picker (test queries only), K, rule, mode.
- Panel 1: SQL.
- Panel 2: candidate table as above; plan tree of chosen and default side by side (`st.graphviz_chart`).
- Panel 3: horizontal interval chart (log x-axis): bar lower→upper, dot median, cross actual.
- Panel 4: chosen vs default actual latency, including overhead.
- Panel 5: whole-test-set summary from exp4: total, p95, regressions, so one good query is not mistaken for the result.

## Demo set
`scripts/pick_demo_queries.py` writes `demo/queries.yaml` with 3 test queries whose default latency is 5–60 s: (a) largest gain, (b) no change (default chosen), (c) a regression or missed interval. Include (c): it shows the limits honestly.

## 15-minute flow
| Min | Content |
|---|---|
| 0–2 | Problem and gap |
| 2–5 | Architecture |
| 5–9 | Results: coverage, Q-error vs K, latency, significance |
| 9–13 | Demo: (a) live, (b) and (c) replay |
| 13–15 | Limitations and future work |

## Pre-flight
`make demo-check`: cluster up, models present, the three queries succeed once, replay works with Docker stopped.
