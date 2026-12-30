"""Charts for a file-ranking run, drawn only from its logged tables: averages, paired differences, project by project.
Usage: python scripts/make_rank_figures.py results/<date>/<id> [out=<dir>] [note="shown under each chart"]
Writes <id>_{rankers,differences,projects}.png and .pdf."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, REST = "#257de0", "#f47230", "#b8b8b8"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
M = "files@5"
WHAT = "files@5: share of the files changed by the real fix that are in the top five"
# per kind of run: main ranker, the same one without stale memories, rows (key, label), differences (a, b, label),
# and the project chart's reference
HISTORY = ("eco-history", "eco-history, stale dropped",
           [("bm25", "Keyword search (BM25)"), ("buglocator", "BugLocator-style"), ("embedding", "File embeddings"),
            ("swerank", "SweRankEmbed-Small*"), ("swerank, whole codebase", "SweRankEmbed-Small, whole codebase"),
            ("code", "Code signals"), ("eco-history, no reader", "Code signals + memory"),
            ("code+reader", "Code signals + reader"), ("eco-history, stale dropped", "ECO-History, stale dropped"),
            ("eco-history, random dropped", "ECO-History, random dropped"),
            ("eco-history", "ECO-History")],
           [("eco-history", "swerank", "ECO-History vs SweRankEmbed-Small*"),
            ("eco-history", "swerank, whole codebase", "ECO-History vs SweRank, whole codebase"),
            ("eco-history", "code+reader", "ECO-History vs same model, no memory"),
            ("eco-history", "eco-history, stale dropped", "ECO-History vs stale dropped"),
            ("eco-history", "eco-history, random dropped", "ECO-History vs random dropped"),
            ("eco-history, stale dropped", "eco-history, random dropped", "Stale dropped vs random dropped"),
            ("eco-history, stale dropped", "code+reader", "Stale dropped vs no memory"),
            ("eco-history", "code+reader+meaning", "ECO-History vs commit meaning only"),
            ("eco-history", "code+reader+habits", "ECO-History vs file habits only"),
            ("eco-history", "eco-history, no reader", "ECO-History vs no reader")],
           ("swerank", "SweRankEmbed-Small*"), "ECO-History", "* re-ranks the same 30 candidate files as our reader")
FIXES = ("code+keep", "code+drop",
         [("semantic", "Semantic search"), ("buglocator", "BugLocator-style"), ("bm25", "Keyword search (BM25)"),
          ("code", "Code search, no memory"), ("code+popular", "+ how often files are fixed"), ("code+similar", "+ files of similar issues"),
          ("code+drop", "+ past fixes, stale dropped"), ("code+trust", "+ past fixes, trust weights"),
          ("code+repair", "+ past fixes, repaired"), ("code+keep", "+ past fixes, all kept")],
         [("code+keep", "code", "All kept vs no memory"), ("code+keep", "code+drop", "All kept vs stale dropped"),
          ("code+drop", "code", "Stale dropped vs no memory"), ("code+repair", "code+keep", "Repaired vs all kept"),
          ("code+trust", "code+keep", "Trust weights vs all kept"), ("code+keep", "code+popular", "All kept vs popularity only"),
          ("code+keep", "code+similar", "All kept vs similar issues only")],
         ("code", "Code search, no memory"), "Past fixes, all kept", "")


def axes(rows: int, title: str, sub: str, note: str):
    h = 1.35 + 0.3 * rows
    fig, ax = plt.subplots(figsize=(7.4, h), dpi=200)
    fig.subplots_adjust(left=0.39, right=0.95, top=1 - 0.68 / h, bottom=(0.62 if note else 0.42) / h)
    fig.text(0.02, 1 - 0.24 / h, title, fontsize=11, color=INK, fontweight="bold")
    fig.text(0.02, 1 - 0.45 / h, sub, fontsize=8, color=MUTED)
    if note:
        fig.text(0.02, 0.1 / h, note, fontsize=7.5, color=MUTED)
    ax.set_ylim(rows - 0.4, -0.6)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8, length=0)
    ax.tick_params(axis="y", colors=INK, labelsize=8.5, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    return fig, ax


def main() -> None:
    base, args = Path(sys.argv[1]), dict(a.split("=", 1) for a in sys.argv[2:])
    out = Path(args.get("out", base.parent))
    out.mkdir(parents=True, exist_ok=True)

    def table(name: str) -> list[dict]:
        with open(f"{base}_{name}.csv") as f:
            return list(csv.DictReader(f))
    summary, paired = table("summary"), table("paired")
    mean = {(r["tasks"], r["ranker"]): r for r in summary}
    main_, drop, rankers, diffs, (ref, ref_label), own, star = HISTORY if ("all", "eco-history") in mean else FIXES
    pair = {(r["ranker"], r["baseline"]): r for r in paired if r["metric"] == M and r.get("tasks", "all") == "all"}
    n, k = int(mean["all", main_]["n"]), int(pair[diffs[0][:2]]["projects"])
    diffs = [d for d in diffs if d[:2] in pair]        # some comparisons exist only in the final test
    data = f"{n:,} issues, {k} projects"
    note = ". ".join(x for x in (star, args.get("note", "")) if x)

    def save(fig, name: str) -> None:
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{base.name}_{name}.{ext}", facecolor="white")
        plt.close(fig)
        print("wrote", out / f"{base.name}_{name}.png")

    vals = sorted(((float(mean["all", key][M]), key, label) for key, label in rankers if ("all", key) in mean), reverse=True)
    fig, ax = axes(len(vals), f"Finding the files to change ({data})", WHAT, note)
    for i, (v, key, _) in enumerate(vals):
        ax.barh(i, v, height=0.56, color=BLUE if key == main_ else ORANGE if key == drop else REST)
        ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=8.5, color=INK, fontweight="bold" if key == main_ else "normal")
    ax.set_yticks(range(len(vals)), [v[2] for v in vals])
    ax.set_xlim(0, max(v[0] for v in vals) * 1.12)
    save(fig, "rankers")

    fig, ax = axes(len(diffs), f"What each part changes ({data})", "Paired difference in files@5, in points. "
                   "Thick line: 95% CI over issues. Thin line: over projects.", note)
    for i, (a, b, _) in enumerate(diffs):
        d, lo, hi, plo, phi = (100 * float(pair[a, b][c]) for c in ("diff", "ci_low", "ci_high", "project_ci_low", "project_ci_high"))
        c = BLUE if lo > 0 or hi < 0 else "#8a8a8a"          # gray: the interval over issues includes zero
        ax.plot([plo, phi], [i, i], color=c, linewidth=1.2)
        ax.plot([lo, hi], [i, i], color=c, linewidth=4, solid_capstyle="round")
        ax.plot(d, i, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(1.01, i, f"{d:+.1f}" if abs(d) >= 0.05 else "0.0", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1.2)
    ax.set_yticks(range(len(diffs)), [d[2] for d in diffs])
    save(fig, "differences")

    if ("all", "swerank, whole codebase") in mean:      # the stronger version, and the one in the registered claim
        ref, ref_label, note = "swerank, whole codebase", "SweRank, whole codebase", args.get("note", "")
    projects = [r["tasks"] for r in summary if r["ranker"] == main_ and r["tasks"] != "all" and " " not in r["tasks"]]
    pts = sorted(((float(mean[p, main_][M]), float(mean[p, ref][M]), p) for p in projects), key=lambda t: t[1] - t[0])
    fig, ax = axes(len(pts), f"Project by project: {own} against {ref_label}", "files@5 per project, largest gain first. "
                   "Number of issues in brackets.", note)
    for i, (a, b, _) in enumerate(pts):
        ax.plot([b, a], [i, i], color=AXIS, linewidth=2, zorder=1)
        ax.plot(b, i, "o", color="#8a8a8a", markersize=8, markeredgecolor="white", label=ref_label if not i else None)
        ax.plot(a, i, "o", color=BLUE, markersize=8, markeredgecolor="white", label=own if not i else None)
    ax.set_yticks(range(len(pts)), [f"{p} ({mean[p, main_]['n']})" for *_, p in pts])
    h = fig.get_figheight()
    fig.legend(loc="upper right", bbox_to_anchor=(0.97, 1 - 0.27 / h), ncol=2, frameon=False, fontsize=8, labelcolor=INK,
               handletextpad=0.2, columnspacing=1)
    save(fig, "projects")


if __name__ == "__main__":
    main()
