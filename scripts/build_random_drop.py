"""Control for dropping stale commits: remove the same number of commits at random and build the same memory.

  python scripts/build_random_drop.py repos=<dir> feats=<dir> names=a,b [tasks=100] [seed=0]

If this costs as much as dropping the stale ones, the loss comes from having less memory, not from which commits went.
Needs the _hist.pkl and _deep.pkl of the project. Writes <feats>/<repo>_rand.pkl:
  {task: {"H": as H_drop, "commit": as commit_fresh}}
"""
import json
import os
import pickle
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT  # noqa: E402
from systems.coding.codesearch import code_terms  # noqa: E402
from systems.coding.history import features, load  # noqa: E402
from build_history_features import pick, seeds  # noqa: E402
from build_rerank_features import ISSUE_TOKENS, Encoder, known, similar_commits  # noqa: E402


def keep_at_random(on: np.ndarray, n_drop: int, seed: int) -> np.ndarray:
    """`on` without `n_drop` of its commits."""
    out = on.copy()
    out[np.random.default_rng(seed).choice(np.flatnonzero(on), n_drop, replace=False)] = False
    return out


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    feats, no = Path(args["feats"]), os.environ["ECO_ONNX_DIR"]
    for name in args["names"].split(","):
        t0, path = time.time(), f"{args['repos']}/{name}.git"
        text = Encoder(no + "/model.onnx", no + "/tokenizer.json", False, feats / f"vec_{name}_text.npz")
        data = {x["id"]: x for x in map(json.loads, open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl"))}
        rows = pick(pickle.load(open(feats / f"{name}.pkl", "rb")), int(args.get("tasks", 100)))
        dense, hist = (pickle.load(open(feats / f"{name}_{s}.pkl", "rb")) for s in ("dense", "hist"))
        h, shas, out = load(path, [data[r["task"]]["base"] for r in rows]), np.array(hist["shas"]), {}
        for r in rows:
            x, task = data[r["task"]], r["task"]
            on = known(path, x["base"], h)
            old = np.isin(np.array(h.shas), shas[np.unpackbits(hist[task]["stale"])[:len(shas)].astype(bool)]) & on
            mask = keep_at_random(on, int(old.sum()), zlib.crc32(task.encode()) + int(args.get("seed", 0)))
            now = int(subprocess.run(["git", "-C", path, "show", "-s", "--format=%ct", x["base"]], capture_output=True, text=True,
                                     check=True).stdout.split()[-1])
            H, *_ = features(h, mask, x["issue"][:8000], r["files"], seeds(r["X"], dense[task]), now)
            v = text(["search_query: " + x["issue"][:1500]], ISSUE_TOKENS)[0]
            out[task] = {"H": H, "commit": similar_commits(h, path, code_terms(x["issue"][:8000]), v, mask, text)}
        text.save()
        with open(feats / f"{name}_rand.pkl", "wb") as g:
            pickle.dump(out, g)
        print(name, "random drop done", len(rows), int(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
