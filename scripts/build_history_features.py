"""Commit-history memory features, one row per task and file, next to the pickles of build_rank_features.py.

  python scripts/build_history_features.py repos=<dir> feats=<dir> names=a,b [workers=4] [tasks=100]

Writes <feats>/<repo>_hist.pkl: {task: {"H": file features, "ctx": issue-level features, "fn": function votes,
"H_drop": the same features when every stale commit is removed first, "stale": packed bits over `shas`,
"stale_share": their share}, "shas": [...]}. With tasks=n, the same n random tasks as build_rerank_features.py.
"""
import json
import pickle
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT  # noqa: E402
from systems.coding.history import features, load, locate, stale  # noqa: E402

SEEDS = 20


def seeds(X: np.ndarray, dense: np.ndarray) -> np.ndarray:
    """Where code search alone would start: reciprocal ranks of its signals, best 20 files."""
    s = np.zeros(len(X))
    for x in (X[:, 0], X[:, 1], dense, X[:, 2] * 1e6 + X[:, 3]):
        r = np.empty(len(x))
        r[np.argsort(-x, kind="stable")] = np.arange(len(x))
        s += np.where(x > 0, 1 / (3 + r), 0)
    s[np.argsort(-s, kind="stable")[SEEDS:]] = 0
    return s / max(s.sum(), 1e-9)


def pick(rows: list[dict], n: int) -> list[dict]:
    """The same random tasks whenever a project has more than n."""
    return rows if len(rows) <= n else sorted(random.Random(0).sample(rows, n), key=lambda r: r["task"])


def build(name: str, repos: str, feats: str, tasks: int) -> str:
    t0 = time.time()
    data = {x["id"]: x for x in map(json.loads, open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl"))}
    rows = pick(pickle.load(open(Path(feats) / f"{name}.pkl", "rb")), tasks)
    dense = pickle.load(open(Path(feats) / f"{name}_dense.pkl", "rb"))
    path = str(Path(repos) / f"{name}.git")
    h = load(path, [data[r["task"]]["base"] for r in rows])
    t1, out = time.time(), {}
    for r in rows:
        x = data[r["task"]]
        on = np.zeros(len(h.shas), dtype=bool)
        for s in subprocess.run(["git", "-C", path, "rev-list", x["base"]], capture_output=True, text=True, check=True).stdout.split():
            if s in h.pos:
                on[h.pos[s]] = True
        now = int(subprocess.run(["git", "-C", path, "show", "-s", "--format=%ct", x["base"]], capture_output=True, text=True, check=True).stdout.split()[-1])
        arg = (x["issue"][:8000], r["files"], seeds(r["X"], dense[r["task"]]), now)
        H, ctx, _, fn = features(h, on, *arg)
        old = stale(h, on, locate(h, on, r["files"])) & on
        H_drop, *_ = features(h, on & ~old, *arg)
        out[r["task"]] = {"H": H, "ctx": ctx, "fn": fn, "H_drop": H_drop, "stale_share": float(old.sum() / max(on.sum(), 1)),
                          "stale": np.packbits(old)}
    with open(Path(feats) / f"{name}_hist.pkl", "wb") as f:
        pickle.dump(out | {"shas": h.shas}, f)
    return f"{name}: {len(rows)} tasks, {len(h.shas)} commits, read {int(t1 - t0)} s, features {int(time.time() - t1)} s"


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    names = args["names"].split(",")
    with ProcessPoolExecutor(int(args.get("workers", 4))) as ex:
        for msg in ex.map(build, names, [args["repos"]] * len(names), [args["feats"]] * len(names),
                          [int(args.get("tasks", 100000))] * len(names)):
            print(msg, flush=True)
