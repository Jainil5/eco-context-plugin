"""Figure for the coding replay, drawn from a logged summary table.
Usage: python scripts/make_replay_figure.py results/2026-12-27/<run_id>_summary.csv"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

src = Path(sys.argv[1])
rows = {(r["policy"], int(r["budget"])): r for r in csv.DictReader(open(src))}
SERIES = [("eco-locate", "ECO-locate (ours)", "#257de0"), ("relevance", "Relevance only", "#f47230"),
          ("relevance+gate", "Relevance + hard validity gate", "#00b894"), ("paper", "Paper's Algorithm 1 (gated)", "#f2a600")]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
budgets = sorted({b for _, b in rows})
fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=200)
for ax, m, title in ((axes[0], "file_recall@5", "Right files among the first 5 named"),
                     (axes[1], "entity_recall", "Right functions / classes named")):
    for key, label, color in SERIES:
        y = [float(rows[key, b][m]) for b in budgets]
        lo, hi = ([float(rows[key, b][f"{m}_{s}"]) for b in budgets] for s in ("lo", "hi"))
        ax.fill_between(budgets, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(budgets, y, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor="white", label=label)
    ax.set_xscale("log")
    ax.set_xticks(budgets, [f"{b:,}" for b in budgets])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Context budget (tokens)", color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
axes[0].set_ylabel("Recall (mean, 95% CI)", color=MUTED, fontsize=9)
n = rows["relevance", budgets[0]]["n"]
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8.5, labelcolor=INK)
fig.suptitle(f"Past fixes as agent memory: {int(n):,} later tasks in 4 held-out repositories", x=0.01, ha="left",
             fontsize=11.5, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0.07, 1, 0.98))
out = src.parent / "replay_test.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
