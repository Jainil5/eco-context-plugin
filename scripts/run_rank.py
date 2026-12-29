"""Does memory of past fixes add anything to code search, and what should happen to stale memories then?

  python scripts/run_rank.py feats=<dir> mode=cv            # design projects, each scored by a model that never saw it
  python scripts/run_rank.py feats=<dir> mode=test out=<tables dir> id=<run id>      # trained on design, scored once

Rankers share one model form (systems/coding/rank.py). Projects get equal weight in training. Every task whose fix
changes a non-test Python file counts, also those where no past fix can help.
  files@5   share of the changed files among the first 5 ranked files
  fns@10    share of the changed functions / classes among the first 10 ranked (a function the fix creates is a miss)
"""
import csv
import json
import pickle
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, load_config  # noqa: E402
from systems.coding.rank import MEMORY_KINDS, file_features, fit, fn_features, log_softmax  # noqa: E402
from build_rank_features import FILE_COLS, FN_COLS  # noqa: E402

FC, NC = {c: i for i, c in enumerate(FILE_COLS)}, {c: i for i, c in enumerate(FN_COLS)}


def first(score: np.ndarray, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-score, kind="stable")[:k]]


def norm(x: np.ndarray) -> np.ndarray:
    return x / x.max() if x.max() > 0 else x


def gold_masks(t: dict) -> tuple[np.ndarray, np.ndarray]:
    gf, ge = set(t["gold"]), set(t["gold_fn"])
    return (np.array([p in gf for p in t["files"]]), np.array([f"{t['files'][i]}::{n}" in ge for i, n in t["fn"]], dtype=bool))


def hard(t: dict) -> tuple[np.ndarray, np.ndarray]:
    """Training candidates: the changed locations, the 60 best by each text signal, and everything a memory or the issue
    names. The same for every treatment. Scoring always ranks all candidates."""
    X, F = t["X"], t["F"]
    keep = t["mask"] | (X[:, FC["path_spelled"]] + X[:, FC["names_named"]] + X[:, FC["fixes_intact"]] + X[:, FC["fixes_stale"]]
                        + X[:, FC["moved_part"]] + X[:, FC["moved_gone"]] > 0)
    for c in ("bm25_file", "bm25_best_fn"):
        keep[first(X[:, FC[c]], 60)] = True
    kf = t["fn_mask"] | (F[:, NC["named"]] + F[:, NC["vote_intact"]] + F[:, NC["vote_part"]] + F[:, NC["vote_gone"]] + F[:, NC["moved_vote"]] > 0)
    kf[first(F[:, NC["bm25_fn"]], 60)] = True
    return keep, kf


def train(tasks: list[dict], memory: str, code: bool) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    n = {r: sum(t["repo"] == r for t in tasks) for r in {t["repo"] for t in tasks}}
    G, names = [], []
    for t in tasks:
        X, names = file_features(t["X"], FC, memory, code, t["dense"])
        G.append((X[t["hard"][0]], t["mask"][t["hard"][0]], 1 / n[t["repo"]]))
    w = fit(G)
    H, fn_names = [], []
    for t, (_, _, wt) in zip(tasks, G):
        if len(t["fn"]):
            X = file_features(t["X"], FC, memory, code, t["dense"])[0]
            F, fn_names = fn_features(t["F"], NC, log_softmax(X @ w)[[i for i, _ in t["fn"]]], memory)
            H.append((F[t["hard"][1]], t["fn_mask"][t["hard"][1]], wt))
    return w, fit(H), names, fn_names


def score(t: dict, files: np.ndarray, fns: np.ndarray | None) -> dict:
    top = {t["files"][i] for i in first(files, 5)}
    out = {"files@5": len(top & set(t["gold"])) / len(t["gold"])}
    if t["gold_fn"]:
        got = {f"{t['files'][t['fn'][i][0]]}::{t['fn'][i][1]}" for i in first(fns, 10)} if fns is not None and len(fns) else set()
        out["fns@10"] = len(got & set(t["gold_fn"])) / len(t["gold_fn"])
    return out


def evaluate(fit_on: list[dict], on: list[dict], alpha: float) -> tuple[dict, dict]:
    res: dict[str, dict[str, dict]] = {}
    for t in on:
        X, F = t["X"], t["F"]
        simi = norm(X[:, FC["simi_intact"]] + X[:, FC["simi_stale"]])
        bm = norm(X[:, FC["bm25_file"]])
        res.setdefault("bm25", {})[t["task"]] = score(t, bm, F[:, NC["bm25_fn"]])
        if t["dense"] is not None:
            res.setdefault("semantic", {})[t["task"]] = score(t, t["dense"], None)
        res.setdefault("buglocator", {})[t["task"]] = score(t, (1 - alpha) * bm + alpha * simi, F[:, NC["bm25_fn"]])
    weights = {}
    for name, memory, code in [("code", "none", True), *[(f"code+{m}", m, True) for m in MEMORY_KINDS[1:]],
                               *[(f"memory-{m}", m, False) for m in ("drop", "repair")]]:
        w, u, names, fn_names = train(fit_on, memory, code)
        weights[name] = {"files": dict(zip(names, w.round(3).tolist())), "functions": dict(zip(fn_names, u.round(3).tolist()))}
        for t in on:
            s = file_features(t["X"], FC, memory, code, t["dense"])[0] @ w
            f = None
            if len(t["fn"]):
                f = fn_features(t["F"], NC, log_softmax(s)[[i for i, _ in t["fn"]]], memory)[0] @ u
            res.setdefault(name, {})[t["task"]] = score(t, s, f)
    return res, weights


def paired(a: dict, b: dict, m: str, tasks: list[str]) -> dict:
    d = [a[t][m] - b[t][m] for t in tasks if m in a[t]]
    rng = random.Random(0)
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
    by: dict[str, list[float]] = {}
    for t, x in zip([t for t in tasks if m in a[t]], d):
        by.setdefault(t.rsplit("-", 1)[0], []).append(x)          # task ids are <project>-<number>
    groups = [(sum(v), len(v)) for v in by.values()]
    clus = sorted(sum(s for s, _ in g) / sum(n for _, n in g)
                  for g in (rng.choices(groups, k=len(groups)) for _ in range(5000)))
    return {"n": len(d), "diff": round(sum(d) / len(d), 4), "ci_low": round(boot[125], 4), "ci_high": round(boot[4874], 4),
            "projects": len(by), "project_ci_low": round(clus[125], 4), "project_ci_high": round(clus[4874], 4),
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d)}


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    cfg = load_config(Path(args.get('cfg', REPO_ROOT / 'configs' / 'rank.yaml')), [])["rank"]

    def load(names: list[str]) -> list[dict]:
        rows = []
        for n in names:
            new = pickle.load(open(Path(args["feats"]) / f"{n}.pkl", "rb"))
            dense = pickle.load(open(Path(args["feats"]) / f"{n}_dense.pkl", "rb")) if args.get("dense", "1") == "1" else {}
            for t in new:
                t["dense"] = dense[t["task"]].astype(np.float64) if dense else None
            rows += new
        return rows

    design = load(cfg["design"])
    tasks = design + (load(cfg["test"]) if args["mode"] == "test" else [])
    for t in tasks:
        t["mask"], t["fn_mask"] = gold_masks(t)
        t["hard"] = hard(t)
    res: dict[str, dict] = {}
    if args["mode"] == "cv":
        on = design
        with ProcessPoolExecutor(4) as ex:
            jobs = [ex.submit(evaluate, [t for t in design if t["repo"] != h], [t for t in design if t["repo"] == h],
                              cfg["alpha"]) for h in cfg["design"]]
        for j in jobs:
            r, weights = j.result()
            for k, v in r.items():
                res.setdefault(k, {}).update(v)
    else:
        on = [t for t in tasks if t["repo"] in cfg["test"]]
        res, weights = evaluate(design, on, cfg["alpha"])
    groups = {"all": [t["task"] for t in on], "past fix in a changed file": [t["task"] for t in on if t["memory_can_help"]],
              "no such past fix": [t["task"] for t in on if not t["memory_can_help"]],
              **{r: [t["task"] for t in on if t["repo"] == r] for r in dict.fromkeys(t["repo"] for t in on)}}
    summary, pairs = [], []
    for g, ids in groups.items():
        for k, v in res.items():
            summary.append({"tasks": g, "ranker": k, "n": len(ids), **{
                m: round(float(np.mean([v[t][m] for t in ids if m in v[t]])), 4) for m in ("files@5", "fns@10")}})
        for a, b in cfg["contrasts"]:
            if a not in res or b not in res:
                continue
            for m in ("files@5", "fns@10"):
                pairs.append({"tasks": g, "ranker": a, "baseline": b, "metric": m, **paired(res[a], res[b], m, ids)})
    for r in summary:
        if r["tasks"] in list(groups)[:3]:
            print(f"{r['tasks'][:26]:<27}{r['ranker']:<15}{r['n']:>5}  files@5 {r['files@5']:.3f}  fns@10 {r['fns@10']:.3f}")
    for r in pairs:
        if r["tasks"] in list(groups)[:2] or r["metric"] == "files@5" and r["tasks"] in groups:
            print(f"{r['tasks'][:20]:<21}{r['ranker']:<13} - {r['baseline']:<13}{r['metric']:<8} {r['diff']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] {r['better']}/{r['worse']}")
    print(json.dumps(weights["code+trust"], indent=0))
    if "out" in args:
        out = Path(args["out"])
        out.mkdir(parents=True, exist_ok=True)
        per = [{"task": t, "ranker": k, **{m: v[t].get(m, "") for m in ("files@5", "fns@10")}} for k, v in res.items() for t in v]
        for suffix, rows in (("summary", summary), ("paired", pairs), ("per_task", per)):
            with (out / f"{args['id']}_{suffix}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        (out / f"{args['id']}_weights.json").write_text(json.dumps(weights, indent=1))


if __name__ == "__main__":
    main()
