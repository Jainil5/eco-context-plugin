"""Second stage: read the functions of the 30 most promising files, and the messages of the most similar commits.

  python scripts/build_rerank_features.py repos=<dir> feats=<dir> swerank=<dir of port_swerank.py> names=a,b [tasks=100]

SweRankEmbed-Small (issue localization model, full precision) embeds the issue and the best functions of each candidate
file. nomic-embed-text embeds the issue and the messages of the 40 most similar commits. Candidates come from a fixed
rank fusion, nothing trained. Writes <feats>/<repo>_deep.pkl:
  {task: {"cand": [file number], "fn": [(file number, function, cosine)], "commit": [(sha, cosine, fused rank)],
          "commit_fresh": the same, retrieved from the commits that are not stale}}
Vectors are cached per text in <feats>/vec_*.npz, so an interrupted run resumes.
"""
import hashlib
import json
import math
import pickle
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT  # noqa: E402
from systems.coding.codesearch import code_terms  # noqa: E402
from systems.coding.history import COLS, load  # noqa: E402
from systems.coding.state import Repo, file_state  # noqa: E402
from build_history_features import pick  # noqa: E402

FILES, PER_FILE, COMMITS = 30, 3, 40
FN_TOKENS, MSG_TOKENS, ISSUE_TOKENS = 200, 64, 512


class Encoder:
    def __init__(self, model: str, tokenizer: str, cls: bool, cache: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        o = ort.SessionOptions()
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.s = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])
        self.tk, self.cls, self.cache = Tokenizer.from_file(tokenizer), cls, cache
        self.tk.no_padding()
        self.vec = {}
        if cache.exists():
            z = np.load(cache)
            self.vec = dict(zip(z["k"].tolist(), z["v"]))

    def __call__(self, texts: list[str], tokens: int) -> np.ndarray:
        keys = [hashlib.sha256(f"{tokens}|{t}".encode()).hexdigest()[:24] for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in self.vec}
        if todo:
            self.tk.enable_truncation(tokens)
            ks = list(todo)
            ids = [e.ids for e in self.tk.encode_batch([todo[k] for k in ks])]
            order = sorted(range(len(ks)), key=lambda i: len(ids[i]))
            for b in range(0, len(order), 16):
                j = order[b:b + 16]
                a = np.zeros((len(j), max(len(ids[i]) for i in j)), np.int64)
                m = a.copy()
                for r, i in enumerate(j):
                    a[r, :len(ids[i])], m[r, :len(ids[i])] = ids[i], 1
                h = self.s.run(None, {"input_ids": a, "attention_mask": m, "token_type_ids": a * 0})[0]
                v = h[:, 0] if self.cls else (h * m[..., None]).sum(1) / m.sum(1, keepdims=True)
                v = v / np.linalg.norm(v, axis=1, keepdims=True)
                for i, x in zip(j, v):
                    self.vec[ks[i]] = x.astype(np.float16)
        return np.stack([self.vec[k] for k in keys]).astype(np.float32)

    def save(self) -> None:
        tmp = self.cache.with_suffix(".tmp.npz")
        np.savez(tmp, k=np.array(list(self.vec)), v=np.stack(list(self.vec.values())))
        tmp.replace(self.cache)


def fuse(signals: list[np.ndarray]) -> np.ndarray:
    s = np.zeros(len(signals[0]))
    for x in signals:
        r = np.empty(len(x))
        r[np.argsort(-x, kind="stable")] = np.arange(len(x))
        s += np.where(x > 0, 1 / (10 + r), 0)
    return s


def best_functions(issue: Counter, ents: dict[str, str], k: int, idf) -> list[str]:
    def score(n: str) -> float:
        c = code_terms(ents[n] + "\n" + n)
        size = sum(c.values())
        return sum(idf(t) * c[t] * 2.2 / (c[t] + 1.2 * (0.25 + 0.75 * size / 80)) for t in issue if t in c)
    return sorted(ents, key=lambda n: (-score(n), n))[:k]


def known(path: str, base: str, h) -> np.ndarray:
    """Which commits existed when the issue was open."""
    on = np.zeros(len(h.shas), dtype=bool)
    for sha in subprocess.run(["git", "-C", path, "rev-list", base], capture_output=True, text=True, check=True).stdout.split():
        if sha in h.pos:
            on[h.pos[sha]] = True
    return on


def similar_commits(h, path: str, q: Counter, v: np.ndarray, mask: np.ndarray, text: Encoder) -> list[tuple[str, float, int]]:
    """The 40 commits in `mask` that share most words with the issue, and how close their messages are in meaning."""
    f = fuse([h.msg.score(q, mask), h.diff.score(q, mask)]) if mask.any() else np.zeros(len(mask))
    top = [int(c) for c in np.argsort(-f, kind="stable")[:COMMITS] if f[c] > 0]
    if not top:
        return []
    msgs = subprocess.run(["git", "-C", path, "show", "-s", "--format=%B%x00", *[h.shas[c] for c in top]],
                          capture_output=True, text=True, errors="replace", check=True).stdout.split("\0")
    msgs = [m.strip()[:600] or "empty" for m in msgs[:len(top)]]
    C = text(["search_document: " + m for m in msgs], MSG_TOKENS)
    return [(h.shas[c], float(s), k) for k, (c, s) in enumerate(zip(top, C @ v))]


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    import os
    feats, sw, no = Path(args["feats"]), args["swerank"], os.environ["ECO_ONNX_DIR"]
    for name in args["names"].split(","):
        t0 = time.time()
        code = Encoder(sw + "/model.onnx", sw + "/tokenizer.json", True, feats / f"vec_{name}_code.npz")
        text = Encoder(no + "/model.onnx", no + "/tokenizer.json", False, feats / f"vec_{name}_text.npz")
        data = {x["id"]: x for x in map(json.loads, open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl"))}
        rows = pick(pickle.load(open(feats / f"{name}.pkl", "rb")), int(args.get("tasks", 100)))
        dense, hist = (pickle.load(open(feats / f"{name}_{s}.pkl", "rb")) for s in ("dense", "hist"))
        shas = np.array(hist["shas"])
        path = f"{args['repos']}/{name}.git"
        repo, h, out = Repo(path), load(path, [data[r["task"]]["base"] for r in rows]), {}
        for i, r in enumerate(rows):
            x, X, H = data[r["task"]], r["X"], hist[r["task"]]["H"]
            tree = repo.tree(x["base"])
            s = fuse([X[:, 0], X[:, 1], dense[r["task"]], H[:, COLS.index("msg_vote")], H[:, COLS.index("diff_vote")],
                      H[:, COLS.index("msg_vote_wide")], X[:, 2] * 1e3 + X[:, 3]])
            cand = [int(f) for f in np.argsort(-s, kind="stable")[:FILES]]
            ents = {f: {n: b for n, (_, _, b) in file_state(repo.show(tree[r["files"][f]]) or "").entities.items()
                        if not n.startswith("<module>")} for f in cand}
            q = code_terms(x["issue"][:8000])
            df = Counter(t for e in ents.values() for b in e.values() for t in set(code_terms(b)) & set(q))
            n = max(sum(map(len, ents.values())), 1)
            fns = [(f, m) for f in cand for m in best_functions(q, ents[f], PER_FILE, lambda t: math.log(1 + (n - df[t] + .5) / (df[t] + .5)))]
            row = {"fn": [], "cand": cand}
            if fns:
                D = code([f"{r['files'][f]}\n{m}\n{ents[f][m]}" for f, m in fns], FN_TOKENS)
                v = code(["Represent this query for searching relevant code: " + x["issue"][:6000]], ISSUE_TOKENS)[0]
                row["fn"] = [(f, m, float(c)) for (f, m), c in zip(fns, D @ v)]
            on = known(path, x["base"], h)
            v = text(["search_query: " + x["issue"][:1500]], ISSUE_TOKENS)[0]
            old = np.unpackbits(hist[r["task"]]["stale"])[:len(shas)].astype(bool)
            fresh = on & ~np.isin(np.array(h.shas), shas[old])
            for key, mask in (("commit", on), ("commit_fresh", fresh)):       # each retrieves its own 40
                row[key] = similar_commits(h, path, q, v, mask, text)
            out[r["task"]] = row
            if i % 25 == 24:
                code.save()
                text.save()
                print(name, i + 1, "of", len(rows), "functions", len(code.vec), "messages", len(text.vec), int(time.time() - t0), "s", flush=True)
        repo.close()
        code.save()
        text.save()
        with open(feats / f"{name}_deep.pkl", "wb") as g:
            pickle.dump(out, g)
        print(name, "done", len(rows), int(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
