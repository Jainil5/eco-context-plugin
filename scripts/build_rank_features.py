"""Features for ranking the files and functions of a repository for one issue: code search, and past-fix memory.

  python scripts/build_rank_features.py repos=<dir of bare clones> names=pytest,xarray out=<dir> [latest=100]

One pickle per repository, a list with one dict per task (every task whose fix changes a non-test Python file, whether
or not memory can help). Memory votes are kept apart by how much of the memory's code is unchanged (intact, partly
changed, all changed), so that one file serves every way of treating stale memory. No label enters a feature.
"""
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, load_config  # noqa: E402
from core.retrieval.bm25 import BM25Index  # noqa: E402
from core.retrieval.dense import normalize  # noqa: E402
from core.retrieval.rrf import rrf  # noqa: E402
from systems.coding.codesearch import CodeSearch, follow, mentions  # noqa: E402
from systems.coding.policies import Experience  # noqa: E402
from systems.coding.state import Repo, is_test  # noqa: E402

TAU = 2.0                    # rank decay of a memory's vote, frozen in configs/replay.yaml
KEY_CHARS, ISSUE_CHARS = 1500, 8000
TOP_FILES = 20               # functions are ranked inside the union of the top files of each signal
FILE_COLS = ["bm25_file", "bm25_best_fn", "path_spelled", "names_named", "size",
             "vote_intact", "vote_part", "vote_gone", "simi_intact", "simi_stale",
             "moved_part", "moved_gone", "fixes_intact", "fixes_stale", "recent_intact", "recent_stale",
             "drop_vote", "drop_recent"]      # drop_*: ranks taken again after stale memories are removed
FN_COLS = ["bm25_fn", "named", "is_class", "size", "vote_intact", "vote_part", "vote_gone", "drop_vote", "moved_vote"]


def build(name: str, vecs: np.ndarray, repos: str, out: str, latest: int) -> str:
    data = [json.loads(l) for l in open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl")]
    keys = [x["issue"][:KEY_CHARS] for x in data]
    pos = {x["id"]: i for i, x in enumerate(data)}
    exps = [Experience(x["id"], x["issue"], x["patch"], x["entities"]) for x in data]
    repo, cs, rows, t0 = Repo(Path(repos) / f"{name}.git"), CodeSearch(), [], time.time()
    ranked = set([i for i, e in enumerate(exps) if e.paths][-latest:])      # earlier issues still serve as memory
    for ti, task in enumerate(data):
        gold = sorted(set(exps[ti].paths))
        if ti not in ranked:
            continue
        tree = {p: s for p, s in repo.tree(task["base"]).items() if not is_test(p)}
        cs.at(tree, repo.show)

        issue = task["issue"][:ISSUE_CHARS]
        bm, fn = cs.search(issue)
        spelled, named = mentions(issue, cs.files)
        files = sorted(tree)
        at = {p: i for i, p in enumerate(files)}
        X = np.zeros((len(files), len(FILE_COLS)), dtype=np.float32)
        col = {c: i for i, c in enumerate(FILE_COLS)}
        X[:, 0] = [bm[p] for p in files]
        X[:, 1] = [max(fn[p].values(), default=0.0) for p in files]
        X[:, 2] = [spelled[p] for p in files]
        X[:, 3] = [len(named[p]) for p in files]
        X[:, 4] = [math.log1p(cs.files[p].length) for p in files]
        pool = [pos[i] for i in task["available"]]
        fn_vote: dict[tuple[str, str], np.ndarray] = {}
        if pool:
            cos = vecs[pool] @ vecs[ti]
            order = [i for i, _ in BM25Index([keys[j] for j in pool]).rank(keys[ti])]
            fused = [i for i, _ in rrf([order, sorted(range(len(pool)), key=lambda i: (-cos[i], i))])]
            newest = {j: r for r, j in enumerate(sorted(pool, key=lambda j: (data[j]["created_at"], j), reverse=True))}
            whole = [i for i in fused if task["validity"][data[pool[i]]["id"]] >= 1]
            whole_rank = {i: r for r, i in enumerate(whole)}
            whole_new = {i: r for r, i in enumerate(sorted(whole, key=lambda i: newest[pool[i]]))}
            for rank, i in enumerate(fused):
                e, v = exps[pool[i]], task["validity"][data[pool[i]]["id"]]
                kind = "intact" if v >= 1 else "part" if v > 0 else "gone"
                half = "intact" if v >= 1 else "stale"
                vote, ents = math.exp(-rank / TAU), [k.split("::", 1) for k in e.entities if "::<module>" not in k]
                gone: dict[str, str | None] = {}
                for p in dict.fromkeys(e.paths):
                    q, moved = p, False
                    if p not in at:
                        names = [n for f, n in ents if f == p]
                        q = follow(p, names, cs.files)
                        gone[p] = q
                        moved = True
                    if q is None:
                        continue
                    share = vote / len(e.paths)
                    if moved:                          # only a repair can use these
                        X[at[q], col[f"moved_{kind}"]] += share
                        continue
                    X[at[q], col[f"vote_{kind}"]] += share
                    X[at[q], col[f"simi_{half}"]] += (1 + cos[i]) / 2 / len(e.paths)
                    X[at[q], col[f"fixes_{half}"]] += 1
                    X[at[q], col[f"recent_{half}"]] = max(X[at[q], col[f"recent_{half}"]], 1 / (1 + newest[pool[i]]))
                    if v >= 1:
                        X[at[q], col["drop_vote"]] += math.exp(-whole_rank[i] / TAU) / len(e.paths)
                        X[at[q], col["drop_recent"]] = max(X[at[q], col["drop_recent"]], 1 / (1 + whole_new[i]))
                for p, n in ents:                      # functions of a moved file: "moved_vote", used by repair only
                    if p not in at:
                        if gone.get(p):
                            fn_vote.setdefault((gone[p], n), np.zeros(5))[4] += vote / len(ents)
                        continue
                    fn_vote.setdefault((p, n), np.zeros(5))[["intact", "part", "gone"].index(kind)] += vote / len(ents)
                    if v >= 1:
                        fn_vote[p, n][3] += math.exp(-whole_rank[i] / TAU) / len(ents)
        near = set()
        for s in (X[:, 0], X[:, 1], X[:, 5:8].sum(1) + X[:, 10:12].sum(1), X[:, 2] + X[:, 3]):
            near |= {int(i) for i in np.argsort(-s, kind="stable")[:TOP_FILES] if s[i] > 0}
        fn_keys, F = [], []
        for i in sorted(near):
            p = files[i]
            ix = cs.files[p]
            for n, length in zip(ix.names, ix.name_len):
                fn_keys.append((i, n))
                F.append([fn[p][n], n in named[p], _is_class(n), math.log1p(length),
                          *fn_vote.get((p, n), (0, 0, 0, 0, 0))])
        rows.append({"repo": name, "task": task["id"], "files": files, "X": X, "gold": gold, "fn": fn_keys,
                     "F": np.array(F, dtype=np.float32).reshape(len(fn_keys), len(FN_COLS)),
                     "gold_fn": sorted(k for k in task["entities"] if "::<module>" not in k),
                     "memory_can_help": any(set(gold) & set(exps[j].paths) for j in pool), "pool": len(pool)})
        if len(rows) % 100 == 0:
            print(name, len(rows), "of", len(data), int(time.time() - t0), "s", flush=True)
    repo.close()
    with open(Path(out) / f"{name}.pkl", "wb") as f:
        pickle.dump(rows, f)
    return f"{name}: {len(rows)} tasks, {int(time.time() - t0)} s"


def _is_class(n: str) -> bool:
    return n.rsplit(".", 1)[-1][:1].isupper()


if __name__ == "__main__":
    from core.llm.cache import DiskCache
    from core.llm.client import EmbeddingClient
    from core.llm.cost import CostLogger, Pricing
    from core.llm.models import get_embeddings
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    cfg = load_config(REPO_ROOT / "configs" / "replay.yaml", [])
    out = Path(args["out"])
    out.mkdir(parents=True, exist_ok=True)
    emb = EmbeddingClient(get_embeddings(), DiskCache(REPO_ROOT / cfg["paths"]["cache"]),
                          CostLogger(out / "costs.jsonl", Pricing(cfg.get("pricing", {}))), method="replay")
    names = args["names"].split(",")
    vecs = []
    for n in names:
        data = [json.loads(l) for l in open(REPO_ROOT / "dataset" / "coding" / f"{n}.jsonl")]
        vecs.append(normalize(np.asarray(emb.embed([x["issue"][:KEY_CHARS] for x in data], stage="construction"),
                                         dtype=np.float32)))
    del emb
    with ProcessPoolExecutor(int(args.get("workers", 3))) as ex:
        for msg in ex.map(build, names, vecs, [args["repos"]] * len(names), [str(out)] * len(names),
                          [int(args.get("latest", 100000))] * len(names)):
            print(msg, flush=True)
