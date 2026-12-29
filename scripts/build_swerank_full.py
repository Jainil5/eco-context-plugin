"""SweRankEmbed-Small as it was published: every function of the whole codebase is a candidate, not our 30 files.

  python scripts/build_swerank_full.py repos=<dir> feats=<dir> swerank=<dir> names=a,b [tasks=100] [tokens=200]

A file scores as its best function or method. Classes that have methods are left out, since their methods are already
candidates. Writes <feats>/<repo>_full.pkl: {task: best cosine per file, in the order of the task's files}; 0 = no function.
Vectors are cached per text, so an interrupted run resumes.
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT  # noqa: E402
from systems.coding.state import Repo, file_state  # noqa: E402
from build_history_features import pick  # noqa: E402
from build_rerank_features import FN_TOKENS, ISSUE_TOKENS, Encoder  # noqa: E402

CHUNK = 2000


def functions(text: str) -> dict[str, str]:
    ents = {n: b for n, (_, _, b) in file_state(text).entities.items() if not n.startswith("<module>")}
    parents = {n.rsplit(".", 1)[0] for n in ents if "." in n}
    return {n: b for n, b in ents.items() if n not in parents}


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    feats, sw, tokens = Path(args["feats"]), args["swerank"], int(args.get("tokens", FN_TOKENS))
    tag = "" if tokens == FN_TOKENS else f"_{tokens}"
    for name in args["names"].split(","):
        t0 = time.time()
        enc = Encoder(sw + "/model.onnx", sw + "/tokenizer.json", True, feats / f"vec_{name}_full{tag}.npz")
        near = feats / f"vec_{name}_code.npz"
        if near.exists():                              # already read for the 30 candidate files
            z = np.load(near)
            enc.vec = dict(zip(z["k"].tolist(), z["v"])) | enc.vec
        data = {x["id"]: x for x in map(json.loads, open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl"))}
        rows = pick(pickle.load(open(feats / f"{name}.pkl", "rb")), int(args.get("tasks", 100)))
        repo = Repo(f"{args['repos']}/{name}.git")
        texts: dict[tuple[str, str], list[str]] = {}   # (path, blob) -> what the model reads
        trees = []
        for r in rows:
            tree = repo.tree(data[r["task"]]["base"])
            keys = [(p, tree[p]) for p in r["files"]]
            for p, b in keys:
                if (p, b) not in texts:
                    texts[p, b] = [f"{p}\n{n}\n{t}" for n, t in functions(repo.show(b) or "").items()]
            trees.append(keys)
        repo.close()
        flat = list(dict.fromkeys(t for v in texts.values() for t in v))
        print(name, len(flat), "functions", int(time.time() - t0), "s", flush=True)
        done = len(enc.vec)
        for i in range(0, len(flat), CHUNK):
            enc(flat[i:i + CHUNK], tokens)
            if len(enc.vec) - done >= CHUNK or i + CHUNK >= len(flat):
                enc.save()
                done = len(enc.vec)
                print(name, min(i + CHUNK, len(flat)), "of", len(flat), int(time.time() - t0), "s", flush=True)
        vec = {k: enc(v, tokens) for k, v in texts.items() if v}
        Q = enc(["Represent this query for searching relevant code: " + data[r["task"]]["issue"][:6000] for r in rows], ISSUE_TOKENS)
        out = {r["task"]: np.array([float((vec[k] @ q).max()) if k in vec else 0.0 for k in keys], dtype=np.float32)
               for r, keys, q in zip(rows, trees, Q)}
        with open(feats / f"{name}_full{tag}.pkl", "wb") as g:
            pickle.dump(out, g)
        print(name, "whole codebase done", len(rows), int(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
