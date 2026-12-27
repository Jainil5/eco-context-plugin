"""Does this machine reproduce an archived run? Compares two *_trace_metrics.csv tables cell by cell.
Usage: python scripts/bridge_check.py <new _trace_metrics.csv> <archived _trace_metrics.csv> [tolerance=0.02]
Exits 1 when any shared (system, budget) mean differs by more than the tolerance."""
import csv
import sys


def load(path):
    return {(r["system"], r["budget"]): r for r in csv.DictReader(open(path)) if r["qtype"] == "ALL"}


new, old = load(sys.argv[1]), load(sys.argv[2])
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
worst = 0.0
for k in sorted(new.keys() & old.keys(), key=lambda k: (int(k[1]), k[0])):
    cells = []
    for m in ("content_recall", "answer_in_ctx"):
        d = float(new[k][m]) - float(old[k][m])
        worst = max(worst, abs(d))
        cells.append(f"{m} {old[k][m]} -> {new[k][m]} ({d:+.4f})")
    print(f"{k[0]:<12} B={k[1]:<5} n={old[k]['n']}->{new[k]['n']}  " + "  ".join(cells))
print(f"largest difference {worst:.4f}, tolerance {tol}: {'OK' if worst <= tol else 'NOT REPRODUCED'}")
sys.exit(worst > tol)
