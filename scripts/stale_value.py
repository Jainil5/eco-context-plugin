"""Is an experience whose code has changed worth less? Usefulness of stale vs still-valid experiences, no selection.

Exploratory (not pre-registered). An experience is useful for a task when it touches a file the task's real fix
changes. Reported over the whole pool and over each task's top 10 by BM25 + dense relevance. Fixes that touch several
files are more likely to be stale AND to overlap anything, so the single-file rows are the fair comparison. The CI
resamples tasks. Usage: python scripts/stale_value.py [split=test]"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, TABLES_DIR, load_config  # noqa: E402
from core.llm.cache import DiskCache  # noqa: E402
from core.llm.client import EmbeddingClient  # noqa: E402
from core.llm.cost import CostLogger, Pricing  # noqa: E402
from core.llm.models import get_embeddings  # noqa: E402
from core.retrieval.bm25 import BM25Index  # noqa: E402
from core.retrieval.dense import normalize  # noqa: E402
from core.retrieval.rrf import rrf  # noqa: E402
from systems.coding.state import parse_patch  # noqa: E402

split = dict(a.split("=", 1) for a in sys.argv[1:]).get("split", "test")
cfg = load_config(REPO_ROOT / "configs" / "replay.yaml")
stamp = time.strftime("%Y%m%d-%H%M%S")
emb = EmbeddingClient(get_embeddings(), DiskCache(REPO_ROOT / cfg["paths"]["cache"]),
                      CostLogger(REPO_ROOT / ".cache" / "stale_value_costs.jsonl", Pricing({})), method="stale_value")
counts: dict[tuple, list] = {}     # (repo, pool, files) -> per task [stale useful, stale n, valid useful, valid n]
for name in cfg["replay"][split]:
    data = [json.loads(l) for l in open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl")]
    keys = [x["issue"][:cfg["replay"]["key_chars"]] for x in data]
    vecs = normalize(np.asarray(emb.embed(keys, stage="construction"), dtype=np.float32))
    files = [{f.path for f in parse_patch(x["patch"])} for x in data]
    pos = {x["id"]: i for i, x in enumerate(data)}
    for ti, x in enumerate(data):
        pool = [pos[i] for i in x["available"]]
        if not files[ti] or not pool:
            continue
        dense = np.argsort(-(vecs[pool] @ vecs[ti]), kind="stable").tolist()
        top = {i for i, _ in rrf([[i for i, _ in BM25Index([keys[j] for j in pool]).rank(keys[ti])], dense])[:10]}
        for kind, members in (("all", range(len(pool))), ("top10", top)):
            for scope in ("any", "single-file"):
                c = [0, 0, 0, 0]
                for i in members:
                    if scope == "single-file" and len(files[pool[i]]) != 1:
                        continue
                    k = 0 if x["validity"][data[pool[i]]["id"]] < 1 else 2
                    c[k] += bool(files[ti] & files[pool[i]])
                    c[k + 1] += 1
                counts.setdefault((name, kind, scope), []).append(c)
for kind in ("all", "top10"):
    for scope in ("any", "single-file"):
        counts["ALL", kind, scope] = [c for n in cfg["replay"][split] for c in counts[n, kind, scope]]
rows, rng = [], np.random.default_rng(0)
for (name, kind, scope), cs in counts.items():
    a = np.array(cs, float)
    ratio = lambda s: (s[..., 0] / s[..., 1]) / (s[..., 2] / s[..., 3])  # noqa: E731
    boot = ratio(np.stack([a[rng.integers(0, len(a), len(a))].sum(0) for _ in range(2000)]))
    t = a.sum(0)
    rows.append({"repo": name, "candidates": kind, "experiences": scope, "tasks": len(a), "stale_n": int(t[1]),
                 "valid_n": int(t[3]), "useful_if_stale": round(t[0] / t[1], 4), "useful_if_valid": round(t[2] / t[3], 4),
                 "ratio": round(float(ratio(t)), 3), "ci_low": round(float(np.percentile(boot, 2.5)), 3),
                 "ci_high": round(float(np.percentile(boot, 97.5)), 3)})
out = TABLES_DIR / f"{stamp}_stale_value_{split}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(out)
for r in rows:
    print(*r.values(), sep="\t")
