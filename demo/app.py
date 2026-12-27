"""BD-04 Streamlit interactive demo (LIVE_DEMO_SPEC.md)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="BD-04 Uncertainty-Aware Cost Model", layout="wide")
st.title("BD-04: Uncertainty-Aware Learned Cost Model Demo")

exp4_path = Path("results/csv/exp4_end_to_end_latency.csv")
mode = st.sidebar.radio("Mode", ["replay", "live"], index=0)
k_val = st.sidebar.selectbox("K (calibration queries)", [0, 5, 10, 20], index=2)
rule = st.sidebar.selectbox("Selection rule", ["upper", "median"], index=0)

if mode == "live":
    st.warning("LIVE mode requires a running target T1 Docker Spark cluster and trained models.")
    st.stop()

if not exp4_path.exists():
    st.info(f"REPLAY data not yet available at `{exp4_path}`. Complete live Spark collection and run Exp4 first.")
    st.stop()

df = pd.read_csv(exp4_path)
ts = str(df["timestamp_utc"].iloc[0]) if not df.empty else "unknown"
st.info(f"REPLAY: recorded {ts}")

queries = sorted(df["query_uid"].unique())
selected_q = st.sidebar.selectbox("Test Query", queries)
sub = df[(df["query_uid"] == selected_q) & (df["rule"] == rule)]

st.subheader("Panel 1: Selected Query")
st.code(f"query_uid = {selected_q} | K = {k_val} | rule = {rule}")

st.subheader("Panel 2: Candidate Results")
st.dataframe(sub, use_container_width=True)

st.subheader("Panel 5: Whole-Test-Set Summary")
summary = df.groupby(["method", "rule"], as_index=False).agg(
    total_s=("total_s", "sum"),
    p95_s=("total_s", lambda s: s.quantile(0.95)),
    regressions=("is_regression", "sum"),
)
st.dataframe(summary, use_container_width=True)
