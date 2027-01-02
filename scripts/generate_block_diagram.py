"""Generate a clean, simple BD-04 architecture block diagram (PNG) for Final_BD04.docx."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path("results/figures/v2/fig0_block_diagram.png")
OUT.parent.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=180)
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 4.4)
ax.axis("off")

def box(x, y, w, h, title, body, fc="#eff6ff", ec="#2563eb", title_c="#1e3a8a", body_fs=7.9):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                       linewidth=1.6, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 0.30, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=title_c)
    ax.text(x + w/2, y + h/2 - 0.14, body, ha="center", va="center", fontsize=body_fs, color="#1e293b", linespacing=1.35)

def arrow(x1, y1, x2, y2, color="#334155"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.5",
                        linewidth=1.5, color=color, mutation_scale=1.0)
    ax.add_patch(a)

# Title
ax.text(5.25, 4.10, "BD-04 Pipeline: Uncertainty-Aware Cost Model & Few-Shot Adaptation", ha="center", va="center",
        fontsize=12.5, fontweight="bold", color="#0f172a")

# Top row: main pipeline
box(0.25, 2.15, 1.75, 1.45, "1. SQL Query\n& Catalyst Plans",
    "Spark 3.5.3\n6 join-hint sets\n(default AQE kept)\n+ CBO est_rows fix\n(85% → 4.4% miss)",
    fc="#eff6ff", ec="#2563eb", title_c="#1e3a8a")

box(2.35, 2.15, 1.80, 1.45, "2. Plan & Resource\nFeatures",
    "Post-order plan tree\nWord2Vec + op/join\none-hot + log rows/B\nAE table stats +\nresource vector",
    fc="#f0fdfa", ec="#0d9488", title_c="#115e59")

box(4.50, 2.15, 1.85, 1.45, "3. M=5 Quantile\nEnsemble + CQR",
    "Post-order LSTM\nPinball loss (q05,\nq50, q95) + split CQR\n90% target interval\n[lower, med, upper]",
    fc="#eef2ff", ec="#4f46e5", title_c="#312e81")

box(6.70, 2.15, 1.75, 1.45, "4. Few-Shot\nAdapter",
    "Encoder frozen!\nK ∈ {5,10,20} queries\nRidge affine (0.5 ms)\nor head fine-tune\n+ LOQO CQR",
    fc="#fffbeb", ec="#d97706", title_c="#92400e")

box(8.80, 2.15, 1.45, 1.45, "5. Risk-Averse\nSelector",
    "Pick candidate\nminimizing upper_s\nCompare vs:\nCatalyst + AQE,\nli2024, LEAP-style",
    fc="#fef2f2", ec="#dc2626", title_c="#991b1b")

arrow(2.05, 2.88, 2.30, 2.88)
arrow(4.20, 2.88, 4.45, 2.88)
arrow(6.40, 2.88, 6.65, 2.88)
arrow(8.50, 2.88, 8.75, 2.88)

# Bottom row: datasets/profiles & evaluation guardrails
box(0.25, 0.35, 3.05, 1.25, "Two Simulated Docker Profiles",
    "Source (S1_dev): 2×2c×1.5 GB, unthrottled (0.986 s med)\nTarget (T1_slow): 1×1c×1.0 GB, tc 200Mbit (1.925 s med)\nNote: blkio not enforced on WSL2 9p mount (R24)",
    fc="#f8fafc", ec="#64748b", title_c="#334155", body_fs=6.9)

box(3.65, 0.35, 3.15, 1.25, "Benchmarks (Laptop Scope, R20/R25)",
    "TPC-H SF1: 110 queries, 2,520 runs (primary, complete)\nTPC-DS SF1: 26/101 v0 queries (partial, q30 stop)\nTPC-H SF10: 3 queries (pilot only)  |  JOB: not run",
    fc="#f8fafc", ec="#64748b", title_c="#334155", body_fs=7.1)

box(7.15, 0.35, 3.10, 1.25, "Evaluation Guardrails",
    "Template-grouped 5-fold splits (zero leakage)\nFailed runs excluded from train, kept in eval\nLive interleaved exp4 measures planning overhead\n(Overall total_s: Catalyst + AQE wins on SF1)",
    fc="#f8fafc", ec="#64748b", title_c="#334155", body_fs=7.1)

arrow(1.75, 1.65, 1.15, 2.10, color="#64748b")
arrow(5.22, 1.65, 5.42, 2.10, color="#64748b")
arrow(8.70, 1.65, 9.50, 2.10, color="#64748b")

fig.tight_layout(pad=0.3)
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved block diagram: {OUT}")
