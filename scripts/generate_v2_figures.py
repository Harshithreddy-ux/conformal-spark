"""Generate clean Stage 6 publication-style figures strictly from results/csv/v2/ (and a106373 comparison)."""
from __future__ import annotations

from pathlib import Path
import io
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path("results/figures/v2")
FIG_DIR.mkdir(parents=True, exist_ok=True)
V2 = Path("results/csv/v2")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
})


def _metrics(df: pd.DataFrame, pcol: str = "median_s") -> dict[str, float]:
    y = df["actual_s"].to_numpy(float)
    p = df[pcol].to_numpy(float)
    m = (y > 0) & (p > 0) & np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    sse = np.sum((y - p) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    cor = np.corrcoef(y, p)[0, 1] if len(y) > 1 else np.nan
    ly, lp = np.log(y), np.log(p)
    lr2 = 1.0 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2)
    lcor = np.corrcoef(ly, lp)[0, 1]
    return {"r2": r2, "cor": cor, "lr2": lr2, "lcor": lcor, "mse": float(np.mean((y - p) ** 2))}


def fig1_old_vs_new() -> None:
    raw = subprocess.check_output(["git", "show", "a106373:results/csv/exp2_uncertainty_calibration.csv"], text=True)
    old = pd.read_csv(io.StringIO(raw))
    old = old[(old["hw_id"] == "source") & (old["method"] == "li2024")]
    new = pd.read_csv(V2 / "exp2_uncertainty_calibration.csv")
    new_li = new[(new["hw_id"] == "source") & (new["method"] == "li2024")]
    new_en = new[(new["hw_id"] == "source") & (new["method"] == "ensemble_cqr")]

    mo = _metrics(old)
    mn = _metrics(new_li)
    me = _metrics(new_en)

    labels = ["Raw R²", "Raw COR", "Log R²", "Log COR"]
    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(x - w, [mo["r2"], mo["cor"], mo["lr2"], mo["lcor"]], w, label="Old a106373 li2024 (n=85, 85% missing est_rows)", color="#94a3b8")
    ax.bar(x, [mn["r2"], mn["cor"], mn["lr2"], mn["lcor"]], w, label="New v2 li2024 (n=420, 4.4% missing est_rows)", color="#2563eb")
    ax.bar(x + w, [me["r2"], me["cor"], me["lr2"], me["lcor"]], w, label="New v2 ensemble_cqr (n=420)", color="#0d9488")
    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.55, 0.72)
    ax.set_ylabel("Metric value")
    ax.set_title("Stage 1: Effect of est_rows Fix & 110-Query Variants (S1_dev)")
    ax.legend(fontsize=8.2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_exp1_old_vs_new.png")
    plt.close(fig)


def fig2_per_template_coverage() -> None:
    d = pd.read_csv(V2 / "exp2_coverage_per_template.csv")
    s = d[(d["hw_id"] == "source") & (d["method"] == "ensemble_cqr")].copy()
    t = d[(d["hw_id"] == "target") & (d["method"] == "ensemble_cqr")].copy()
    m = s.merge(t, on="split_group", suffixes=("_src", "_tgt"))
    m["tnum"] = m["split_group"].str.split(":").str[1].astype(int)
    m = m.sort_values("coverage_src")

    y = np.arange(len(m))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    ax.barh(y - h / 2, m["coverage_src"] * 100, h, label="Source (S1_dev, mean 78.3%)", color="#2563eb")
    ax.barh(y + h / 2, m["coverage_tgt"] * 100, h, label="Target zero-shot (T1_slow, mean 85.7%)", color="#f59e0b")
    ax.axvline(90, color="#dc2626", linestyle="--", linewidth=1.3, label="90% target coverage")
    ax.set_yticks(y)
    ax.set_yticklabels([f"Q{n} (n={int(np_)})" for n, np_ in zip(m["tnum"], m["n_plans_src"])], fontsize=8.5)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Empirical Interval Coverage (%)")
    ax.set_title("Per-Template 90% CQR Coverage (ensemble_cqr, all 22 TPC-H templates)")
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_exp2_per_template_coverage.png")
    plt.close(fig)


def fig3_few_shot_adaptation() -> None:
    fwd = pd.read_csv(V2 / "exp3_few_shot_adaptation_summary_mean_sd.csv")
    rev = pd.read_csv(V2 / "exp3_reverse_adaptation_summary_mean_sd.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.8), sharex=True)

    for col, (title, df) in enumerate((("Forward: S1_dev → T1_slow (2.10× simulated change)", fwd), ("Reverse: T1_slow → S1_dev (slow → fast)", rev))):
        zs = df[df["method"] == "zero_shot"].iloc[0]
        to = df[df["method"] == "target_only"].iloc[0]
        for method, label, color, marker in (
            ("few_shot_affine", "few_shot_affine (0.5 ms)", "#2563eb", "o"),
            ("few_shot_head", "few_shot_head (encoder frozen)", "#0d9488", "s"),
        ):
            sub = df[df["method"] == method].sort_values("K")
            ks = sub["K"].to_numpy()
            axes[0, col].errorbar(ks, sub["med_qerror_mean"], yerr=sub["med_qerror_sd"], marker=marker, color=color, capsize=3, label=label)
            axes[1, col].errorbar(ks, sub["coverage_mean"] * 100, yerr=sub["coverage_sd"] * 100, marker=marker, color=color, capsize=3, label=label)

        axes[0, col].axhline(zs["med_qerror_mean"], color="#dc2626", linestyle=":", label=f"zero_shot ({zs['med_qerror_mean']:.2f})")
        axes[0, col].axhline(to["med_qerror_mean"], color="#64748b", linestyle="--", label=f"target_only ({to['med_qerror_mean']:.2f})")
        axes[0, col].set_title(title)
        axes[0, col].set_xticks([5, 10, 20])
        if col == 0:
            axes[0, col].set_ylabel("Median Q-error (mean ± SD)")
        axes[0, col].legend(fontsize=7.6)

        axes[1, col].axhline(zs["coverage_mean"] * 100, color="#dc2626", linestyle=":", label=f"zero_shot ({zs['coverage_mean']*100:.1f}%)")
        axes[1, col].axhline(to["coverage_mean"] * 100, color="#64748b", linestyle="--", label=f"target_only ({to['coverage_mean']*100:.1f}%)")
        axes[1, col].axhline(90, color="#16a34a", linestyle="-", linewidth=1.1, label="90% target")
        axes[1, col].set_ylim(28, 102)
        axes[1, col].set_xlabel("K (target calibration queries; K=50 skipped, pool≤25)")
        if col == 0:
            axes[1, col].set_ylabel("Interval Coverage % (mean ± SD)")
        axes[1, col].legend(fontsize=7.3, loc="lower right")

    fig.suptitle("Stage 3: Few-Shot Hardware Adaptation (5 Nested Draws per K)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig3_exp3_few_shot_adaptation.png")
    plt.close(fig)


def fig4_live_exp4_latency() -> None:
    d4 = pd.read_csv(V2 / "exp4_end_to_end_latency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.9))
    for ax, hw, title in (
        (axes[0], "target", "T1_slow (target, 22 v0 queries)"),
        (axes[1], "source", "S1_dev (source, 22 v0 queries)"),
    ):
        sub = d4[d4["hw_id"] == hw]
        rows = []
        for (m, r, k), g in sub.groupby(["method", "rule", "K"]):
            qm = g.groupby("query_uid").agg(ex=("latency_s", "median"), tot=("total_s", "median"), fail=("status", lambda s: (s != "ok").any()))
            rows.append({"label": f"{m}\n({r}, K={k})", "exec_s": qm["ex"].sum(), "plan_s": max(0.0, qm["tot"].sum() - qm["ex"].sum()), "fail": int(qm["fail"].sum())})
        sdf = pd.DataFrame(rows).sort_values("exec_s")
        x = np.arange(len(sdf))
        ax.bar(x, sdf["exec_s"], color="#2563eb", label="Execution time (sum of medians)")
        ax.bar(x, sdf["plan_s"], bottom=sdf["exec_s"], color="#f59e0b", label="Planning + inference overhead")
        for i, (_, rw) in enumerate(sdf.iterrows()):
            txt = f"{rw['exec_s']+rw['plan_s']:.1f}s"
            if rw["fail"] > 0:
                txt += f"\n({rw['fail']} OOM)"
            ax.text(i, rw["exec_s"] + rw["plan_s"] + 1.0, txt, ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(sdf["label"], fontsize=7.2, rotation=28, ha="right")
        ax.set_ylabel("Workload latency across 22 queries (s)")
        ax.set_title(title)
        ax.set_ylim(0, max((sdf["exec_s"] + sdf["plan_s"]).max() * 1.24, 10))
        ax.legend(fontsize=7.8)
    fig.suptitle("Stage 3: Live Interleaved Exp4 — Execution vs Total Time incl. Planning", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig4_exp4_live_latency.png")
    plt.close(fig)


def fig5_stage4_equal_coverage() -> None:
    d = pd.read_csv(V2 / "stage4_uncertainty_baselines.csv")
    keep = ["ensemble_cqr", "zero_shot_gbr_cqr", "mc_dropout_cqr"]
    labels = ["Ensemble CQR\n(BD-04)", "Zero-Shot GBR\n(structural)", "MC-Dropout CQR\n(T=30)"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), sharey=True)
    for ax, hw, title in (
        (axes[0], "source", "Source (S1_dev, in-distribution)"),
        (axes[1], "target", "Target (T1_slow, 2.10× shift)"),
    ):
        sub = d[(d["hw_id"] == hw) & (d["method"].isin(keep))].set_index("method").loc[keep]
        x = np.arange(len(keep))
        colors = ["#2563eb", "#0d9488", "#94a3b8"]
        bars = ax.bar(x, sub["eq_cov90_mean_log_width"], color=colors, width=0.58)
        for b, cov in zip(bars, sub["coverage"]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}\n(act. {cov*100:.0f}%)", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title)
        ax.set_ylim(0, 4.15)
        if hw == "source":
            ax.set_ylabel("Mean Log-Width at Equal 90% Coverage (lower = sharper)")
    fig.suptitle("Stage 4: Equal-Coverage (90%) Width — In-Dist vs Simulated Resource & Network Change", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig5_stage4_equal_coverage.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_old_vs_new()
    fig2_per_template_coverage()
    fig3_few_shot_adaptation()
    fig4_live_exp4_latency()
    fig5_stage4_equal_coverage()
    print("Generated 5 Stage 6 figures in", FIG_DIR)
