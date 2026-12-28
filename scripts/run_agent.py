"""Agent experiment, generation half: the same agent with four memories, one patch each.

  python scripts/run_agent.py stage=memory split=dev|test repos=<bare clones> verified=<Verified parquet> out=<dir>
  python scripts/run_agent.py stage=agent repos=<bare clones> out=<dir> [n=<tasks>] [minutes=<limit>]

Two stages, because the embedding model and a local LLM may not fit in memory together. The first writes every arm's
memory text to <out>/tasks.jsonl; the second only reads that file.

Tasks: SWE-bench Verified, annotated "<15 min fix", with at least one available past fix in a file the real fix
changes (the replay's eligibility rule). Resumable: finished (task, arm) pairs in <out>/agent.jsonl are skipped.
Grade the patches with scripts/grade_agent.py.
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, load_config  # noqa: E402
from core.retrieval.bm25 import BM25Index  # noqa: E402
from core.retrieval.dense import normalize  # noqa: E402
from core.retrieval.rrf import rrf  # noqa: E402
from core.rundir import git_state  # noqa: E402
from systems.coding.agent import Workspace, chat, run_agent  # noqa: E402
from systems.coding.policies import POLICIES, Experience, choose, render, token_cost  # noqa: E402
from systems.coding.state import Repo, file_state  # noqa: E402

args = dict(a.split("=", 1) for a in sys.argv[1:])
cfg = load_config(REPO_ROOT / "configs" / "agent.yaml", [a for a in sys.argv[1:] if a.startswith("agent.")])
A, out = cfg["agent"], Path(args["out"])
out.mkdir(parents=True, exist_ok=True)


def memories(task: dict, ti: int, ex: list, vecs, pool: list[int], repo: Repo) -> dict[str, tuple[str, list[str], list[float]]]:
    """arm -> (memory text, files it names, validity of each shown experience)."""
    tree = repo.tree(task["base"])

    def state_of(path):
        return file_state(repo.show(tree[path])) if path in tree else None

    P, q = vecs[pool], vecs[ti]
    cos = P @ q
    bm = BM25Index([ex[j].issue[:A["key_chars"]] for j in pool]).rank(ex[ti].issue[:A["key_chars"]])
    dense = sorted(range(len(pool)), key=lambda i: (-cos[i], i))
    order = [i for i, _ in rrf([[i for i, _ in bm], dense])]
    valid = np.array([task["validity"][ex[j].id] for j in pool])
    res = {}
    for arm, pname in A["arms"].items():
        if pname is None:
            res[arm] = ("", [], [])
            continue
        p = POLICIES[pname]
        r = [render(ex[j], p.style, p.refresh, state_of, tree) for j in pool]
        cost = np.array([token_cost(t) for t, *_ in r])
        places = [(set(r[i][3]), {k for k in ex[j].entities if "::<module>" not in k}) for i, j in enumerate(pool)]
        S = choose(p, order, (1 + cos) / 2, P @ P.T, valid, cost, A["memory_budget"], places)
        res[arm] = ("\n\n".join(r[i][0] for i in S), list(dict.fromkeys(f for i in S for f in r[i][3])),
                    [float(valid[i]) for i in S])
    return res


def build_tasks(split: str) -> None:
    import pyarrow.parquet as pq

    from core.llm.cache import DiskCache
    from core.llm.client import EmbeddingClient
    from core.llm.cost import CostLogger, Pricing
    from core.llm.models import get_embeddings

    verified = {r["instance_id"]: r for r in pq.read_table(args["verified"]).to_pylist()}
    emb = EmbeddingClient(get_embeddings(), DiskCache(REPO_ROOT / cfg["paths"]["cache"]),
                          CostLogger(out / "costs.jsonl", Pricing(cfg.get("pricing", {}))), method="agent")
    rows = []
    for name in A[split]:
        data = [json.loads(l) for l in open(REPO_ROOT / "dataset" / "coding" / f"{name}.jsonl")]
        ex = [Experience(x["id"], x["issue"], x["patch"], x["entities"]) for x in data]
        pos = {x["id"]: i for i, x in enumerate(data)}
        vecs = normalize(np.asarray(emb.embed([x["issue"][:A["key_chars"]] for x in data], stage="construction"),
                                    dtype=np.float32))
        repo = Repo(Path(args["repos"]) / f"{name}.git")
        for ti, x in enumerate(data):
            gold, pool = set(ex[ti].paths), [pos[i] for i in x["available"]]
            if (x["id"] not in verified or verified[x["id"]]["difficulty"] != "<15 min fix"
                    or not any(gold & set(ex[j].paths) for j in pool)):
                continue
            mem = memories(x, ti, ex, vecs, pool, repo)
            rows.append({"task": x["id"], "repo": name, "base": x["base"], "issue": x["issue"][:A["issue_chars"]],
                         "gold_files": ex[ti].paths,
                         "gold_entities": [e for e in x["entities"] if "::<module>" not in e],
                         "memory": {a: {"text": t, "files": f, "validity": v} for a, (t, f, v) in mem.items()}})
        repo.close()
    rows.sort(key=lambda r: r["task"])
    random.Random(0).shuffle(rows)                     # fixed order: stopping early leaves a random sample
    if split == "test":
        rows = rows[A["skip_tasks"]:]
    (out / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "config.yaml").write_text(yaml.safe_dump({**cfg, "split": split, "git": git_state()}, sort_keys=False))
    print("tasks", len(rows))


def run_tasks() -> None:
    tasks = [json.loads(l) for l in (out / "tasks.jsonl").read_text().splitlines()]
    tasks = tasks[:int(args.get("n", A["n_tasks"]))]
    key, arms = os.environ.get(A["api_key_env"], "none"), list(A["arms"])
    log = out / "agent.jsonl"
    done = {(r["task"], r["arm"]) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    deadline = time.time() + 60 * float(args.get("minutes", 1e9))
    print("tasks", len(tasks), "done", len(done), flush=True)
    for k, x in enumerate(tasks, 1):
        text = {a: x["memory"][a]["text"] for a in arms}
        todo = [a for a in arms if (x["task"], a) not in done]
        if not todo:
            continue
        if time.time() > deadline:
            print("time limit, stopping between tasks", flush=True)
            break

        def one(arm: str) -> dict:
            t0, repo = time.time(), Repo(Path(args["repos"]) / f"{x['repo']}.git")
            try:
                res = run_agent(Workspace(repo, x["base"], A["max_lines"], A["max_hits"]), x["issue"][:A["issue_chars"]], text[arm], A["explore"], A["attempts"],
                                lambda m, tools: chat(A, m, tools, key))
            finally:
                repo.close()
            return {**{f: x[f] for f in ("task", "repo", "base", "gold_files", "gold_entities")}, **res,
                    "seconds": round(time.time() - t0, 1)}

        # an arm whose memory text is identical to another arm's gets the same run: any difference would be noise
        first = {a: next(b for b in todo if text[b] == text[a]) for a in todo}
        unique = list(dict.fromkeys(first.values()))
        with ThreadPoolExecutor(A["parallel_arms"]) as pool:
            ran = dict(zip(unique, pool.map(one, unique)))
        with log.open("a") as f:
            for a in todo:
                f.write(json.dumps({**ran[first[a]], "arm": a, "memory_files": x["memory"][a]["files"],
                                    "memory_validity": x["memory"][a]["validity"],
                                    "copied_from": None if first[a] == a else first[a]}) + "\n")
        print(k, x["task"], {a: (r["end"], r["turns"], bool(set(r["edited"]) & set(x["gold_files"])),
                                 int(r["seconds"])) for a, r in ran.items()}, flush=True)


if args["stage"] == "memory":
    build_tasks(args["split"])
else:
    run_tasks()
