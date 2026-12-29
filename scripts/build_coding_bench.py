"""Build the chronological replay benchmark from SWE-bench and real git history. No LLM, no test execution.

  python scripts/build_coding_bench.py swebench=<test.parquet> repos=<dir of bare clones> [only=pytest,xarray]
                                       [last=300: only each project's latest issues]

Each SWE-bench instance is used twice: as a TASK (its issue text at its base commit) and, once its fix has landed, as
an EXPERIENCE for later tasks. Leakage control: an experience exists for a task only if the commit where the fixed
code first appears is an ancestor of the task's base commit. Dates are not trusted for this, history is.

Writes dataset/coding/<repo>.jsonl, one row per instance, tasks in creation order:
  entities     {"path::name": text right after the fix}
  landed       commit where that text first appears after the base commit (null: never found, not an experience)
  available    ids of the experiences that exist at this task's base commit
  validity     {experience id: V at this task's base commit}
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT  # noqa: E402
from systems.coding.state import Repo, apply_patch, file_state, parse_patch, validity  # noqa: E402

MAX_LANDING_COMMITS = 60    # commits touching the file that are searched for the merged fix


def entities_after_fix(repo: Repo, base: str, patch: str) -> dict[tuple[str, str], str]:
    ents = {}
    for fp in parse_patch(patch):
        old = repo.show(f"{base}:{fp.path}")
        new = apply_patch(old, fp) if old is not None else None
        if new:
            for name, text in file_state(new[0]).touched_entities(new[1]).items():
                ents[(fp.path, name)] = text
    return ents


def landing_commit(repo: Repo, base: str, ents: dict) -> str | None:
    """First commit after `base` in which every touched entity reads exactly as the fix left it."""
    paths = sorted({p for p, _ in ents})
    tips = ["HEAD"]
    if repo.git("merge-base", "--is-ancestor", base, "HEAD") is None:     # developed on another branch (docker/compose v1)
        tips = (repo.git("for-each-ref", "--contains", base, "--format=%(refname)", "refs/heads") or "").split() or tips
    log = (repo.git("log", "--reverse", "--topo-order", "--format=%H", *tips, f"^{base}", "--", *paths) or "").split()
    for c in log[:MAX_LANDING_COMMITS]:
        def state_of(path, c=c):
            t = repo.show(f"{c}:{path}")
            return file_state(t) if t is not None else None
        if validity(ents, state_of) == 1.0:
            return c
    return None


def build(name: str, rows: list[dict], repo_path: str) -> tuple[str, list[dict], dict]:
    repo = Repo(repo_path)
    known = [r for r in sorted(rows, key=lambda r: (r["created_at"], r["instance_id"]))
             if repo.git("cat-file", "-e", r["base_commit"]) is not None]
    out, ents = [], {}
    for r in known:
        e = entities_after_fix(repo, r["base_commit"], r["patch"])
        ents[r["instance_id"]] = e
        out.append({"id": r["instance_id"], "repo": name, "base": r["base_commit"], "created_at": r["created_at"],
                    "issue": r["problem_statement"], "patch": r["patch"],
                    "entities": {f"{p}::{n}": t for (p, n), t in e.items()},
                    "landed": landing_commit(repo, r["base_commit"], e) if e else None})
    landed = {x["landed"]: [] for x in out if x["landed"]}
    for x in out:
        if x["landed"]:
            landed[x["landed"]].append(x["id"])
    for x in out:
        before = repo.ancestors(x["base"]) & landed.keys()
        x["available"] = sorted(i for c in before for i in landed[c] if i != x["id"])
        tree = repo.tree(x["base"])

        def state_of(path):
            sha = tree.get(path)
            return file_state(repo.show(sha)) if sha else None
        x["validity"] = {i: round(validity(ents[i], state_of), 4) for i in x["available"]}
    repo.close()
    stats = {"instances": len(rows), "base_in_clone": len(known), "with_entities": sum(bool(x["entities"]) for x in out),
             "landed": sum(bool(x["landed"]) for x in out)}
    return name, out, stats


if __name__ == "__main__":
    import pyarrow.parquet as pq
    args = dict(a.split("=", 1) for a in sys.argv[1:])
    by_repo: dict[str, list[dict]] = {}
    for r in pq.read_table(args["swebench"]).to_pylist():
        by_repo.setdefault(r["repo"].split("/")[1], []).append(r)
    if "last" in args:
        by_repo = {n: sorted(r, key=lambda x: (x["created_at"], x["instance_id"]))[-int(args["last"]):] for n, r in by_repo.items()}
    only = args["only"].split(",") if "only" in args else sorted(by_repo)
    jobs = [(n, by_repo[n], str(Path(args["repos"]) / f"{n}.git")) for n in only
            if (Path(args["repos"]) / f"{n}.git").exists()]
    out_dir = REPO_ROOT / "dataset" / "coding"
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(args.get("workers", 3))) as ex:
        for name, rows, stats in ex.map(build, *zip(*jobs)):
            (out_dir / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            v = [x for r in rows for x in r["validity"].values()]
            print(name, stats, f"mean pool {len(v) / max(len(rows), 1):.0f}, V=1 in {sum(x == 1 for x in v) / max(len(v), 1):.0%}"
                  f" of (task, experience) pairs", flush=True)
