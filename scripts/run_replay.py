"""Chronological replay of past fixes as agent memory: does the context point at the right code, and is it still true?

  python scripts/run_replay.py split=dev|test

Needs dataset/coding/*.jsonl (scripts/build_coding_bench.py) and embeddings; makes no LLM calls. Per task, policy and
budget it records:
  file_recall     share of the files the real fix changed that the context names (localization)
  file_recall@5   the same over the first 5 distinct files named, so that naming more files earns nothing
  entity_recall   same for functions / classes
  stale_exp       share of the shown experiences with V < 1 (the paper's stale-context incidence)
  stale_lines     share of the shown code lines that no longer exist in the repository: wrong information
A task counts when at least one available experience touches one of its files; otherwise no memory policy can help.
Task success is NOT measured: no agent runs. H1 of the paper is therefore tested on its retrieval half only.
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, TABLES_DIR, load_config  # noqa: E402
from core.eval.compare import bootstrap_ci  # noqa: E402
from core.llm.cache import DiskCache  # noqa: E402
from core.llm.client import EmbeddingClient  # noqa: E402
from core.llm.cost import CostLogger, Pricing  # noqa: E402
from core.llm.models import get_embeddings  # noqa: E402
from core.retrieval.bm25 import BM25Index  # noqa: E402
from core.retrieval.dense import normalize  # noqa: E402
from core.retrieval.rrf import rrf  # noqa: E402
from core.rundir import new_run_dir  # noqa: E402
from systems.coding.policies import POLICIES, Experience, Policy, choose, render, token_cost  # noqa: E402
from systems.coding.state import Repo, file_state  # noqa: E402

args = dict(a.split("=", 1) for a in sys.argv[1:])
cfg = load_config(REPO_ROOT / "configs" / "replay.yaml", [a for a in sys.argv[1:] if a.startswith("replay.")])
split = args.get("split", "dev")
POLICIES = {**POLICIES, **{k: Policy(**v) for k, v in (cfg["replay"].get("extra") or {}).items()}}
repos_dir = Path(args["repos"])
budgets = cfg["budgets"]
ORDER = ["hot-files", *POLICIES]
METRICS = ("file_recall", "file_recall@5", "entity_recall", "stale_exp", "stale_lines", "n_files", "n_exp", "tokens")

run = new_run_dir(cfg, f"replay_{split}")
emb = EmbeddingClient(get_embeddings(), DiskCache(REPO_ROOT / cfg["paths"]["cache"]),
                      CostLogger(run / "costs.jsonl", Pricing(cfg.get("pricing", {}))), method="replay")
rows, skipped = [], defaultdict(int)
print("paper_lambda", cfg["replay"]["paper_lambda"])
for name in cfg["replay"][split]:
    data = [json.loads(l) for l in open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl")]
    keys = [x["issue"][:cfg["replay"]["key_chars"]] for x in data]
    vecs = normalize(np.asarray(emb.embed(keys, stage="construction"), dtype=np.float32))
    pos = {x["id"]: i for i, x in enumerate(data)}
    exps = [Experience(x["id"], x["issue"], x["patch"], x["entities"]) for x in data]
    repo = Repo(repos_dir / f"{name}.git")
    for ti, task in enumerate(data):
        gold_f = set(exps[ti].paths)
        gold_e = {k for k in task["entities"] if "::<module>" not in k}
        pool = [pos[i] for i in task["available"]]
        if not gold_f or not any(gold_f & set(exps[j].paths) for j in pool):
            skipped[name] += 1
            continue
        tree = repo.tree(task["base"])

        def state_of(path):
            return file_state(repo.show(tree[path])) if path in tree else None

        P = vecs[pool]
        cos = P @ vecs[ti]
        bm = BM25Index([keys[j] for j in pool]).rank(keys[ti])
        dense = sorted(range(len(pool)), key=lambda i: (-cos[i], i))
        fused = [i for i, _ in rrf([[i for i, _ in bm], dense])]
        newest = sorted(range(len(pool)), key=lambda i: (data[pool[i]]["created_at"], i), reverse=True)
        valid = np.array([task["validity"][data[j]["id"]] for j in pool])
        rendered = {}
        for style, refresh in {(p.style, p.refresh) for p in POLICIES.values()}:
            r = [render(exps[j], style, refresh, state_of, tree) for j in pool]
            rendered[style, refresh] = r, np.array([token_cost(t) for t, *_ in r])
        for pname, p in POLICIES.items():
            r, cost = rendered[p.style, p.refresh]
            places = [(set(r[i][3]), {k for k in exps[j].entities if "::<module>" not in k}) for i, j in enumerate(pool)]
            for b in budgets:
                S = choose(p, newest if p.select == "recent" else fused, (1 + cos) / 2, P @ P.T, valid, cost, b,
                           places, lam=cfg["replay"]["paper_lambda"])
                files = list(dict.fromkeys(f for i in S for f in r[i][3]))
                ents = {k for i in S for k in exps[pool[i]].entities}
                shown, stale = sum(r[i][1] for i in S), sum(r[i][2] for i in S)
                rows.append({"repo": name, "task": task["id"], "policy": pname, "budget": b, "pool": len(pool),
                             "pool_valid": float((valid == 1).mean()),
                             "file_recall": len(gold_f & set(files)) / len(gold_f),
                             "file_recall@5": len(gold_f & set(files[:5])) / len(gold_f), "n_files": len(files),
                             "entity_recall": len(gold_e & ents) / len(gold_e) if gold_e else None,
                             "stale_exp": float(np.mean(valid[S] < 1)) if S else None,
                             "stale_lines": stale / shown if shown else None,
                             "n_exp": len(S), "tokens": int(cost[S].sum()) if S else 0})
                assert rows[-1]["tokens"] <= b
        # control: no experiences at all, just the paths that were fixed most often so far
        freq = Counter(f for j in pool for f in exps[j].paths)
        ranked = [f for f, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))]
        for b in budgets:
            files, used = [], 0
            for f in ranked:
                c = token_cost(f)
                if used + c <= b:
                    files.append(f)
                    used += c
            rows.append({"repo": name, "task": task["id"], "policy": "hot-files", "budget": b, "pool": len(pool),
                         "pool_valid": float((valid == 1).mean()), "file_recall": len(gold_f & set(files)) / len(gold_f),
                         "file_recall@5": len(gold_f & set(files[:5])) / len(gold_f), "n_files": len(files),
                         "entity_recall": 0.0 if gold_e else None, "stale_exp": None, "stale_lines": None,
                         "n_exp": 0, "tokens": used})
    repo.close()
    print(name, "tasks", len({x['task'] for x in rows if x['repo'] == name}), "skipped", skipped[name], flush=True)

(run / "replay.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
by = defaultdict(dict)
for x in rows:
    by[x["policy"], x["budget"]][x["task"]] = x
out = []
for (p, b), d in sorted(by.items(), key=lambda kv: (kv[0][1], ORDER.index(kv[0][0]))):
    row = {"policy": p, "budget": b, "n": len(d)}
    for m in METRICS:
        xs = [x[m] for x in d.values() if x[m] is not None]
        row[m] = round(float(np.mean(xs)), 4) if xs else ""
        if m in ("file_recall", "file_recall@5", "entity_recall"):
            row[f"{m}_lo"], row[f"{m}_hi"] = (round(v, 4) for v in bootstrap_ci(xs))
    out.append({**row, "run_id": run.name})
pairs = []
for a, ref in cfg["replay"]["contrasts"]:
    for b in budgets:
        for m in ("file_recall", "file_recall@5", "entity_recall", "stale_lines"):
            d = [by[a, b][t][m] - by[ref, b][t][m] for t in by[a, b]
                 if by[a, b][t][m] is not None and by[ref, b][t][m] is not None]
            if not d:                                  # the hot-files control shows no code, so no stale lines
                continue
            rng = random.Random(0)
            boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
            pairs.append({"policy": a, "baseline": ref, "budget": b, "metric": m, "n": len(d),
                          "mean_diff": round(sum(d) / len(d), 4), "ci_low": round(boot[125], 4),
                          "ci_high": round(boot[4874], 4), "better": sum(x > 0 for x in d),
                          "worse": sum(x < 0 for x in d), "run_id": run.name})
per_repo = []
for name in cfg["replay"][split]:
    for (p, b), d in by.items():
        xs = [x for x in d.values() if x["repo"] == name]
        if xs:
            per_repo.append({"repo": name, "policy": p, "budget": b, "n": len(xs), **{
                m: round(float(np.mean(v)), 4) if (v := [x[m] for x in xs if x[m] is not None]) else ""
                for m in METRICS}, "run_id": run.name})
for suffix, table in (("summary", out), ("paired", pairs), ("per_repo", per_repo)):
    path = TABLES_DIR / f"{run.name}_{suffix}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("wrote", path.relative_to(REPO_ROOT))
print(f"pool: {np.mean([x['pool'] for x in rows]):.0f} experiences, {np.mean([x['pool_valid'] for x in rows]):.0%} with V=1")
print(f"{'policy':<20}{'B':>6}" + "".join(f"{m:>15}" for m in METRICS))
for r in out:
    print(f"{r['policy']:<20}{r['budget']:>6}" + "".join(f"{r[m]:>15}" for m in METRICS))
for r in pairs:
    print(f"{r['policy']:<18} - {r['baseline']:<16} B={r['budget']:<5} {r['metric']:<14} {r['mean_diff']:+.3f} "
          f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  {r['better']}/{r['worse']}")
