"""Semantic code search: each file as its path, docstring and the names it defines, embedded; one cosine per file.

  python scripts/build_dense_files.py repos=<dir> feats=<dir of build_rank_features.py> names=a,b

Writes <feats>/<repo>_dense.pkl: {task: cosines in the order of that task's `files`}. Embeddings are kept in
<feats>/<repo>_vecs.npz, so an interrupted run resumes.
"""
import ast
import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT  # noqa: E402
from core.llm.models import get_embeddings  # noqa: E402
from core.retrieval.dense import normalize  # noqa: E402
from systems.coding.state import Repo, file_state, is_test  # noqa: E402

CHARS = 1200


def skeleton(text: str, path: str) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            doc = (ast.get_docstring(ast.parse(text)) or "")[:300]
    except (SyntaxError, ValueError, RecursionError):
        doc = ""
    names = [n for n in file_state(text).entities if not n.startswith("<module>")]
    return f"search_document: {path}\n{doc}\n{', '.join(names)}"[:CHARS]     # the prefixes nomic was trained with


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    emb, feats = get_embeddings(), Path(args["feats"])
    for name in args["names"].split(","):
        t0, repo = time.time(), Repo(Path(args["repos"]) / f"{name}.git")
        data = {x["id"]: x for x in map(json.loads, open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl"))}
        rows = [(r["task"], r["files"]) for r in pickle.load(open(feats / f"{name}.pkl", "rb"))]
        text_of: dict[tuple[str, str], str] = {}
        texts: dict[str, str] = {}
        per = {}
        for task, files in rows:
            tree = {p: s for p, s in repo.tree(data[task]["base"]).items() if not is_test(p)}
            assert sorted(tree) == files
            for p, s in tree.items():
                if (p, s) not in text_of:
                    t = skeleton(repo.show(s) or "", p)
                    k = hashlib.sha256(t.encode()).hexdigest()
                    text_of[p, s], texts[k] = k, t
            per[task] = [text_of[p, tree[p]] for p in files]
        repo.close()
        f = feats / f"{name}_vecs.npz"
        have = dict(np.load(f)) if f.exists() else {}
        todo = sorted((k for k in texts if k not in have), key=lambda k: len(texts[k]))
        print(name, "skeletons", len(texts), "to embed", len(todo), int(time.time() - t0), "s", flush=True)
        for i in range(0, len(todo), 32):
            for k, v in zip(todo[i:i + 32], emb.embed_documents([texts[k] for k in todo[i:i + 32]])):
                have[k] = np.asarray(v, dtype=np.float32)
            if i % 960 == 928:
                np.savez(f, **have)
                print(name, i + 32, int(time.time() - t0), "s", flush=True)
        np.savez(f, **have)
        q = normalize(np.asarray([emb.embed_query("search_query: " + data[t]["issue"][:1500]) for t, _ in rows], dtype=np.float32))
        out = {t: normalize(np.stack([have[k] for k in per[t]])) @ q[i] for i, (t, _) in enumerate(rows)}
        with open(feats / f"{name}_dense.pkl", "wb") as g:
            pickle.dump(out, g)
        print(name, "done", int(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
