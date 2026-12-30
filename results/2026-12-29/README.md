# Does memory of past fixes add to code search, and should stale memories be dropped? (2026-12-29)

**Yes, it adds a little; and no, they should not be dropped.** On 3,336 issues
from 16 projects never used before, adding past fixes to a code search raised
files@5 from 0.632 to 0.648. Dropping the stale memories first gave 0.638, so
it lost about two thirds of that gain. Both registered claims pass.

The effects are small: 1.6 and 1.1 points. **Repairing stale memories added
nothing** over keeping them unchanged, and neither did learning a separate
trust weight for them.

This measures whether the right files are found, not whether bugs get fixed.
The [agent experiment](../2026-12-28/README.md) found no measurable gain there.

## Setup

The rule was committed in `configs/rank.yaml` (commit `a9f05a0`) before any
test project was scored, and the test was scored once. The code did not change
in between.

- **Task:** given an issue, rank the project's Python files and functions as
  they were when the issue was open. *files@5* is the share of the files changed
  by the real fix that are in the top five; *fns@10* is the same for functions.
- **Test issues:** 3,413 issues, of which 3,336 have a fix that changes a
  non-test Python file. They are all the SWE-bench test issues of six projects,
  and the latest 300 issues (before that filter) of ten more from its train split.
- **Memory:** earlier fixes in the same project. One is *stale* when any
  function it touched has different text at the issue's commit.
- **Rankers:** one linear model per treatment, trained only on six other
  projects. All share the same code search (keyword search on files and
  functions, semantic search, names mentioned in the issue) and differ only in
  what they see of the memory.

| Ranker | What it sees of past fixes |
|---|---|
| code | nothing |
| code+drop | stale ones removed |
| code+keep | all of them, unchanged |
| code+repair | all, with moved and renamed files followed |
| code+trust | all, with separate learned weights for stale ones |
| code+popular | only how often and how recently each file was fixed |
| code+similar | only which files the similar past issues changed |

## Results

![Files found by each ranker](rank_test_rankers.png)

| Ranker | files@5 | fns@10 |
|---|---|---|
| keyword search (BM25) | 0.513 | 0.329 |
| BugLocator-style baseline | 0.490 | 0.329 |
| code | 0.632 | 0.421 |
| code+drop | 0.638 | 0.427 |
| **code+keep** | **0.648** | 0.433 |
| code+repair | 0.648 | 0.433 |
| code+trust | 0.645 | 0.434 |
| code+popular | 0.638 | 0.425 |
| code+similar | 0.644 | 0.434 |

The fns@10 differences below use the 3,053 issues where that measure is
defined. The table's averages are over all rows, as in
`rank_test_summary.csv`.

### Registered claims (files@5)

![Paired differences with 95% intervals](rank_test_differences.png)

| Claim | Difference | 95% CI over issues | 95% CI over projects | Projects up / same / down | Verdict |
|---|---|---|---|---|---|
| 1. Memory adds to code search (keep − code) | +0.016 | [0.009, 0.022] | [0.009, 0.022] | 11 / 1 / 4 | **pass, general** |
| 2. Dropping stale memories loses part of it (keep − drop) | +0.011 | [0.005, 0.016] | [0.003, 0.017] | 10 / 2 / 4 | **pass, general** |

"General" is the registered wording for a project-level interval above zero. It
does not mean every project gains. With every project counted equally, the
means are +0.011 and +0.008. The issue-level intervals were recomputed with
separate code and match.

![Gain in each project](rank_test_projects.png)

### Exploratory

| Comparison | files@5 | 95% CI over issues | fns@10 | 95% CI over issues |
|---|---|---|---|---|
| keep − code | (claim 1) | | +0.012 | [0.006, 0.019] |
| keep − drop | (claim 2) | | +0.006 | [0.000, 0.012] |
| drop − code | +0.005 | [-0.000, 0.011] | +0.006 | [0.000, 0.012] |
| repair − keep | -0.000 | [-0.000, 0.000] | -0.000 | [-0.001, 0.000] |
| trust − keep | -0.003 | [-0.007, 0.001] | +0.001 | [-0.003, 0.005] |
| keep − popular | +0.010 | [0.004, 0.015] | +0.008 | [0.002, 0.015] |
| keep − similar | +0.004 | [-0.001, 0.008] | -0.001 | [-0.004, 0.003] |

- **Memory is more than popularity:** *keep* beats a ranker that only knows
  which files are fixed often. Most of the gain comes from similar past issues.
- **Memory can also mislead.** When an earlier fix touched one of the right files
  (2,445 issues), *keep* gains 3.0 points over code search, [2.3, 3.8]. When none
  did (891 issues), it loses 2.4 points, [1.3, 3.5]. This split uses the real
  answer, so a tool could not know it in advance.

### The design projects showed the same pattern

Leave-one-project-out on the six design projects (1,868 issues, `design_cv_*`):
code 0.761, drop 0.769, keep 0.783, repair 0.783, trust 0.784. The effects were
somewhat larger there (+0.022 and +0.015). Those projects were seen during design,
so only the test above counts as evidence.

## What this does and does not support

- **Supported:** a memory of past fixes should not discard a memory because its
  code has changed. This challenges tools, and our own paper's design, that
  treat a code mismatch as a reason to exclude.
- **Not supported:** that repair helps once code search is present. The earlier
  repair gain ([2026-12-27](../2026-12-27/README.md)) was measured on memory
  alone, with no code search to compare with.
- **Not new:** combining past bugs with code search. BugLocator, Ye et al.
  (FSE 2014) and *Improving Code Localization with Repository Memory*
  (arXiv 2510.01003) already do it. The new part would be measuring what the
  staleness filter costs. We found no earlier study of that, but we have only read
  search summaries of the closest papers; read them in full before claiming it.

## Limits

- The effects are small, and there is no evidence that they change what an agent
  achieves.
- *Drop* also leaves fewer memories. No arm dropped the same number at random,
  so the result says that dropping costs accuracy, not that stale memories are
  better than intact ones. The [next test](../2026-12-30/README.md) added that control: there, dropping
  stale commits did no better than dropping at random.
- "Stale" means the text changed. A filter that reads the code and judges
  whether the lesson still holds could do better; it was not tested.
- The ranker is linear, and only Python projects from SWE-bench were used.
- The BugLocator baseline is our own simplified version, not the original tool.

## Files

- `rank_test_summary.csv`, `rank_test_paired.csv`: averages and comparisons,
  overall, by group and by project.
- `rank_test_per_task.csv`: every issue. `rank_test_weights.json`: the models.
- `rank_test_{rankers,differences,projects}` (`.png`, `.pdf`): the charts, drawn from these tables by
  `scripts/make_rank_figures.py results/2026-12-29/rank_test`.
- `design_cv_*`: the design-stage results.
- `history_design_*`: design-stage results of the next model, ECO-History, on 22 projects. Not a test; its final test is
  in [2026-12-30](../2026-12-30/README.md).

To rerun: `scripts/build_coding_bench.py`, `scripts/build_rank_features.py` and
`scripts/build_dense_files.py`, then
`scripts/run_rank.py feats=<dir> mode=test out=results/2026-12-29 id=rank_test`.
