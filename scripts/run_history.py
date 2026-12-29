"""Does the whole commit history help to find the files an issue is about, and what does dropping stale commits cost?

  python scripts/run_history.py design=<feats dir> mode=cv [names=a,b]      # each project scored by a model that never saw it
  python scripts/run_history.py design=<feats dir> test=<feats dir> repos=<dir> mode=test out=<tables dir> id=<run id>

Registered in configs/history.yaml. Projects get equal weight in training. files@k is the share of the files changed by
the real fix among the first k; acc@k is 1 when all of them are there (the measure of the localization papers).
"""
import csv
import json
import pickle
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, load_config  # noqa: E402
from systems.coding.fusion import groups  # noqa: E402
from systems.coding.history import COLS  # noqa: E402
from systems.coding.rank import fit  # noqa: E402
from systems.coding.state import is_test  # noqa: E402
from build_rank_features import FILE_COLS  # noqa: E402

FC = {c: i for i, c in enumerate(FILE_COLS)}
RANKERS = {                                            # trained; the feature groups each one sees
    "code": ("code",),
    "code+reader": ("code", "reader"),
    "code+reader+issues": ("code", "reader", "issues"),
    "code+reader+habits": ("code", "reader", "habits"),
    "code+reader+words": ("code", "reader", "habits", "words"),
    "code+reader+meaning": ("code", "reader", "meaning"),
    "eco-history": ("code", "reader", "habits", "words", "meaning"),
    "eco-history, stale dropped": ("code", "reader", "habits_drop", "words_drop", "meaning_drop"),
    "eco-history, random dropped": ("code", "reader", "habits_rand", "words_rand", "meaning_rand"),
    "eco-history, no reader": ("code", "habits", "words", "meaning"),
    "code+issues": ("code", "issues"),
    "history only": ("habits", "words", "meaning"),
}
METRICS = ("files@1", "files@5", "files@10", "acc@5")


def changed_files(repo: str, shas: list[str]) -> dict[str, list[str]]:
    out = {}
    for i in range(0, len(shas), 500):
        text = subprocess.run(["git", "-C", repo, "show", "--diff-merges=first-parent", "--name-only", "--format=%x01%H", *shas[i:i + 500]],
                              capture_output=True, text=True, errors="replace", check=True).stdout
        for block in text.split("\x01")[1:]:
            head, *paths = block.split("\n")
            out[head] = [p for p in paths if p.endswith(".py") and not is_test(p)]
    return out


def load(name: str, feats: str, repos: str) -> list[dict]:
    rows, hist, deep, dense = (pickle.load(open(f"{feats}/{name}{s}.pkl", "rb")) for s in ("", "_hist", "_deep", "_dense"))
    rand = pickle.load(open(f"{feats}/{name}_rand.pkl", "rb"))
    full = Path(f"{feats}/{name}_full.pkl")            # needed for the test only: nothing is trained on it
    full = pickle.load(open(full, "rb")) if full.exists() else {}
    out = []
    changed = changed_files(f"{repos}/{name}.git", sorted({c[0] for d in deep.values() for c in d["commit"] + d["commit_fresh"]}
                                                          | {c[0] for d in rand.values() for c in d["commit"]}))
    for r in rows:
        if r["task"] not in deep or r["task"] not in hist:
            continue
        h, X = hist[r["task"]], r["X"]
        g = groups(r, h, deep[r["task"]], dense[r["task"]], changed, FC, rand[r["task"]])
        gold = set(r["gold"])
        y = np.array([p in gold for p in r["files"]])
        simi, bm = X[:, FC["simi_intact"]] + X[:, FC["simi_stale"]], X[:, 0]
        fixed = {"bm25": bm, "embedding": dense[r["task"]], "swerank": g.pop("plain"),
                 "buglocator": 0.7 * bm / max(bm.max(), 1e-9) + 0.3 * simi / max(simi.max(), 1e-9)}
        if full:
            fixed["swerank, whole codebase"] = full[r["task"]].astype(float)
        hard = y | (X[:, FC["path_spelled"]] > 0)      # training candidates, the same for every ranker
        hard[deep[r["task"]]["cand"]] = True
        for x in (X[:, 0], X[:, 1], dense[r["task"]], *(h["H"][:, COLS.index(c)] for c in ("msg_vote", "msg_vote_wide", "diff_vote_wide", "cochange"))):
            hard[np.argsort(-x, kind="stable")[:40]] = True
        out.append({"repo": name, "task": r["task"], "y": y, "gold": len(gold), "hard": hard, "g": {k: v.astype(np.float32) for k, v in g.items()},
                    "fixed": fixed, "stale": h["stale_share"], "commits": int(round(np.expm1(h["ctx"]["n_commits"])))})
    return out


def score(t: dict, s: np.ndarray) -> dict[str, float]:
    hit = t["y"][np.argsort(-s, kind="stable")]
    return {**{f"files@{k}": float(hit[:k].sum() / t["gold"]) for k in (1, 5, 10)}, "acc@5": float(hit[:5].sum() == t["gold"])}


def matrix(t: dict, names: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([t["g"][n] for n in names], 1).astype(np.float64)


def evaluate(train: list[dict], on: list[dict], l2: float) -> tuple[dict, dict]:
    n: dict[str, int] = {}
    for t in train:
        n[t["repo"]] = n.get(t["repo"], 0) + 1
    res = {k: {t["task"]: score(t, t["fixed"][k]) for t in on} for k in on[0]["fixed"] if all(k in t["fixed"] for t in on)}
    weights = {}
    for name, cols in RANKERS.items():
        w = fit([(matrix(t, cols)[t["hard"]], t["y"][t["hard"]], 1 / n[t["repo"]]) for t in train], l2=l2)
        weights[name] = w.round(4).tolist()
        res[name] = {t["task"]: score(t, matrix(t, cols) @ w) for t in on}
    return res, weights


def paired(a: dict, b: dict, m: str, tasks: list[str], repo_of: dict[str, str], draws: int = 10000) -> dict:
    d = np.array([a[t][m] - b[t][m] for t in tasks])
    rng = np.random.default_rng(0)
    boot = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)])
    names = sorted({repo_of[t] for t in tasks})
    parts = [d[[repo_of[t] == n for t in tasks]] for n in names]
    s, c = np.array([p.sum() for p in parts]), np.array([len(p) for p in parts])
    pick = rng.integers(0, len(names), (draws, len(names)))
    clus = np.sort(s[pick].sum(1) / c[pick].sum(1))
    lo, hi = int(draws * 0.025), int(draws * 0.975) - 1
    return {"n": len(d), "diff": round(float(d.mean()), 4), "ci_low": round(float(boot[lo]), 4), "ci_high": round(float(boot[hi]), 4),
            "projects": len(names), "project_ci_low": round(float(clus[lo]), 4), "project_ci_high": round(float(clus[hi]), 4),
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()),
            "projects_better": int(sum(p.mean() > 1e-9 for p in parts)), "projects_worse": int(sum(p.mean() < -1e-9 for p in parts))}


def main() -> None:
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    cfg = load_config(REPO_ROOT / "configs" / "history.yaml", [])["history"]
    l2, repos = float(args.get("l2", cfg["l2"])), args["repos"]

    def load_all(names: list[str], feats: str) -> dict[str, list[dict]]:
        with ProcessPoolExecutor(3) as ex:
            return dict(zip(names, ex.map(load, names, [feats] * len(names), [repos] * len(names))))
    design = load_all(args["names"].split(",") if "names" in args else cfg["design"], args["design"])
    if args["mode"] == "cv":
        on, res, names = design, {}, list(design)
        with ProcessPoolExecutor(3) as ex:
            jobs = [ex.submit(evaluate, [t for n in names if n != h for t in design[n]], design[h], l2) for h in names]
            for j in jobs:
                for k, v in j.result()[0].items():
                    res.setdefault(k, {}).update(v)
        weights = None
    else:
        on = load_all(cfg["test"], args["test"])
        res, weights = evaluate([t for v in design.values() for t in v], [t for v in on.values() for t in v], l2)
    tasks = [t for v in on.values() for t in v]
    if args["mode"] == "test":
        missing = {k for a, b in cfg["contrasts"] for k in (a, b) if len(res.get(k, ())) != len(tasks)}
        if missing:
            raise SystemExit(f"not ready, no scores for: {sorted(missing)}")
    repo_of = {t["task"]: t["repo"] for t in tasks}
    groups_of = {"all": list(repo_of), **{n: [t["task"] for t in v] for n, v in on.items()}}
    summary = [{"tasks": g, "ranker": k, "n": len(ids), **{m: round(float(np.mean([v[t][m] for t in ids])), 4) for m in METRICS}}
               for g, ids in groups_of.items() for k, v in res.items() if all(t in v for t in ids)]
    pairs = [{"ranker": a, "baseline": b, "metric": m, **paired(res[a], res[b], m, list(repo_of), repo_of)}
             for a, b in cfg["contrasts"] if len(res.get(a, ())) == len(res.get(b, ())) == len(tasks) for m in METRICS]
    for r in summary:
        if r["tasks"] == "all":
            print(f"{r['ranker']:<28}{r['n']:>5}  " + "  ".join(f"{m} {r[m]:.3f}" for m in METRICS))
    for r in pairs:
        if r["metric"] in ("files@1", "files@5"):
            print(f"{r['ranker']:<27} - {r['baseline']:<27}{r['metric']} {r['diff']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] "
                  f"projects [{r['project_ci_low']:+.4f}, {r['project_ci_high']:+.4f}] {r['projects_better']}/{r['projects_worse']}")
    facts = [{"project": n, "tasks": len(v), "commits": int(np.median([t["commits"] for t in v])), "files": int(np.median([len(t["y"]) for t in v])),
              "stale_share": round(float(np.mean([t["stale"] for t in v])), 3)} for n, v in on.items()]
    print("stale share", np.mean([t["stale"] for t in tasks]).round(3))
    if "out" in args:
        out = Path(args["out"])
        out.mkdir(parents=True, exist_ok=True)
        per = [{"task": t, "ranker": k, **s} for k, v in res.items() for t, s in v.items()]
        for suffix, rows in (("summary", summary), ("paired", pairs), ("per_task", per), ("projects", facts)):
            with (out / f"{args['id']}_{suffix}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)
        if weights:
            (out / f"{args['id']}_weights.json").write_text(json.dumps({"groups": RANKERS, "weights": weights}, indent=0))


if __name__ == "__main__":
    main()
