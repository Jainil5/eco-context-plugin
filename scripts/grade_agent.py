"""Agent experiment, grading half: official SWE-bench tests in the prebuilt images, then paired arm contrasts.

  <python with "swebench<5"> scripts/grade_agent.py run <out> <SWE-bench Verified as json> [workers]     # needs docker
  python scripts/grade_agent.py report <out> <tables dir> <run id>

`run` grades each distinct (task, patch) once, so arms that produced the same patch share one verdict, and removes a
task's image when it is done. An empty patch is unresolved without a test run.
"""
import csv
import hashlib
import json
import random
import subprocess
import sys
from collections import defaultdict
from math import comb
from pathlib import Path


def rows_of(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "agent.jsonl").read_text().splitlines()]


def patch_key(r: dict) -> str:
    return hashlib.sha256((r["task"] + r["patch"]).encode()).hexdigest()[:12]


def run(out: Path, dataset: Path, workers: int) -> None:
    f = out / "grades.json"
    grades = json.loads(f.read_text()) if f.exists() else {}
    todo = defaultdict(dict)
    for r in rows_of(out):
        if r["patch"] and patch_key(r) not in grades:
            todo[r["task"]][patch_key(r)] = r["patch"]
    tasks = sorted(todo)
    for at in range(0, len(tasks), workers):
        batch = tasks[at:at + workers]
        for k in range(max(len(todo[t]) for t in batch)):   # the harness takes one patch per task and run
            preds = [{"instance_id": t, "model_name_or_path": key, "model_patch": p}
                     for t in batch for key, p in list(todo[t].items())[k:k + 1]]
            pf = out / "preds.json"
            pf.write_text(json.dumps(preds))
            run_id = f"{out.name}-{batch[0]}-{k}"
            r = subprocess.run([sys.executable, "-m", "swebench.harness.run_evaluation", "-d", str(dataset), "-p",
                                pf.name, "--max_workers", str(workers), "--cache_level", "instance", "-t", "900",
                                "-id", run_id], cwd=out, capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"harness failed on {[p['instance_id'] for p in preds]}\n{r.stderr[-2000:]}")
            for p in preds:
                d = out / "logs" / "run_evaluation" / run_id / p["model_name_or_path"] / p["instance_id"]
                rep = d / "report.json"
                grades[p["model_name_or_path"]] = (
                    json.loads(rep.read_text())[p["instance_id"]]["resolved"] if rep.exists() else None)
            f.write_text(json.dumps(grades))
        for t in batch:
            image = f"swebench/sweb.eval.x86_64.{t.replace('__', '_1776_')}:latest"
            subprocess.run(["docker", "rmi", "-f", image], capture_output=True)
        print(at + len(batch), "of", len(tasks), {t: [grades[k] for k in todo[t]] for t in batch}, flush=True)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def metrics(r: dict, grades: dict) -> dict:
    gold = set(r["gold_files"])
    return {"resolved": bool(r["patch"]) and grades.get(patch_key(r)),
            "edited_gold": bool(gold & set(r["edited"])), "opened_gold": bool(gold & set(r["opened"])),
            "memory_names_gold": bool(gold & set(r["memory_files"])), "patched": bool(r["patch"]),
            "turns": r["turns"], "prompt_tokens": r["usage"].get("prompt_tokens", 0)}


def report(out: Path, tables: Path, run_id: str) -> None:
    grades = json.loads((out / "grades.json").read_text())
    by = defaultdict(dict)
    for r in rows_of(out):
        by[r["arm"]][r["task"]] = metrics(r, grades)
    arms = list(by)
    tasks = sorted(set.intersection(*(set(d) for d in by.values())))
    broken = [t for t in tasks if any(by[a][t]["resolved"] is None for a in arms)]   # the harness gave no verdict
    tasks = [t for t in tasks if t not in broken]
    print("tasks", len(tasks), "excluded, no verdict:", broken)
    names = list(by[arms[0]][tasks[0]])
    tables.mkdir(parents=True, exist_ok=True)
    summary = [{"arm": a, "n": len(tasks), **{m: round(sum(by[a][t][m] for t in tasks) / len(tasks), 4) for m in names},
                "run_id": run_id} for a in arms]
    pairs = []
    for a, b in [("repair", "drop"), ("repair", "keep"), ("repair", "none"), ("keep", "drop"), ("keep", "none"),
                 ("drop", "none")]:
        for m in ("resolved", "edited_gold", "opened_gold"):
            d = [int(by[a][t][m]) - int(by[b][t][m]) for t in tasks]
            rng = random.Random(0)
            boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(5000))
            w, l = d.count(1), d.count(-1)
            pairs.append({"arm": a, "baseline": b, "metric": m, "n": len(d), "diff": round(sum(d) / len(d), 4),
                          "ci_low": round(boot[125], 4), "ci_high": round(boot[4874], 4), "better": w, "worse": l,
                          "mcnemar_p": round(mcnemar(w, l), 4), "run_id": run_id})
    per = [{"task": t, "arm": a, **by[a][t], "run_id": run_id} for t in tasks for a in arms]
    for name, rows in (("summary", summary), ("paired", pairs), ("per_task", per)):
        with (tables / f"{run_id}_{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        if name != "per_task":
            for r in rows:
                print({k: v for k, v in r.items() if k != "run_id"})


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), int(sys.argv[4]) if len(sys.argv) > 4 else 2)
    else:
        report(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
