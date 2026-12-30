# ECO-History: the final test (2026-12-30)

**All three registered claims hold.** On 1,437 issues from 15 projects never scored before, ECO-History puts 68.9% of the
files that need changing in its top five. SweRankEmbed-Small, a code-search model trained for this task, finds 65.0%
when it searches the whole codebase.

Most of that lead does not come from memory. Combining code search with the code reader gives 3.1 of the 3.9 points;
the commit history adds the other 0.8. That second gain is small and its interval only just clears zero.

This measures whether the right files are found, not whether bugs get fixed. The
[agent experiment](../2026-12-28/README.md) found no measurable gain there, and it used an earlier method.

## Setup

The model, the claims and the pass rule were committed in `configs/history.yaml` (commit `953d188`) before any test
project was scored. The test was run once, and no scoring code changed in between.

- **Task:** given an issue, rank the project's Python files as they were when the issue was open. *files@5* is the share
  of the files changed by the real fix that are in the top five.
- **Test issues:** the latest 100 usable issues of each project (GitPython has 68, twisted 69), from the train split of
  SWE-bench.
- **ECO-History:** a linear ranker trained on 22 other projects (1,929 issues). It makes no LLM calls. It combines:
  - *code*: keyword search, file embeddings, and names mentioned in the issue
  - *reader*: SweRankEmbed-Small's scores for the best functions in 30 candidate files
  - *memory*: every earlier commit, by its words, its meaning, and how files are usually changed
- **Stale commit:** one that touched a function which was changed again later, or a file that is gone. That is 85% of
  commits.
- **Random dropped:** the same number of commits removed at random, with the memory rebuilt in the same way.

## Results

![Files found by each ranker](history_test_rankers.png)

| Ranker | files@1 | files@5 | files@10 |
|---|---|---|---|
| file embeddings | 0.242 | 0.473 | 0.577 |
| keyword search (BM25) | 0.265 | 0.509 | 0.624 |
| BugLocator-style baseline | 0.240 | 0.509 | 0.628 |
| code | 0.380 | 0.629 | 0.718 |
| SweRankEmbed-Small on our 30 files | 0.413 | 0.641 | 0.717 |
| SweRankEmbed-Small, whole codebase | 0.427 | 0.650 | 0.718 |
| code + memory, no reader | 0.378 | 0.657 | 0.752 |
| ECO-History, stale dropped | 0.449 | 0.675 | 0.744 |
| ECO-History, random dropped | 0.453 | 0.680 | 0.749 |
| code + reader, no memory | 0.446 | 0.682 | 0.743 |
| **ECO-History** | 0.449 | **0.689** | 0.758 |

### Registered claims (files@5)

![Paired differences with 95% intervals](history_test_differences.png)

| Claim | Difference | 95% CI over issues | 95% CI over projects | Projects up / same / down | Verdict |
|---|---|---|---|---|---|
| 1. Beats SweRank on the whole codebase | +0.039 | [0.025, 0.054] | [0.023, 0.054] | 14 / 0 / 1 | **holds, general** |
| 2. History adds to code + reader | +0.008 | [0.0005, 0.015] | [0.002, 0.013] | 11 / 0 / 4 | **holds, general, but barely** |
| 3. Dropping stale commits costs accuracy | +0.014 | [0.007, 0.022] | [0.007, 0.022] | 13 / 0 / 2 | **holds, general** |

"General" is the registered wording for a project-level interval above zero. It does not mean every project gains.
Separate code gives the same differences and matching intervals. The three claims were judged one at a time, as
registered. Claim 2 is the weak one: its p-value is about 0.03, which would fail a strict (Bonferroni) correction for
three claims.

![ECO-History against SweRank in each project](history_test_projects.png)

### Registered secondary question: is "stale" a good reason to drop a commit?

**No. The stale rule picks no better than chance.** Stale dropped minus random dropped is -0.005, [-0.013, 0.002]. The rule was
to say this only if the upper end stayed below +0.010.

So the cost in claim 3 is mostly the cost of having less memory. It does not show that stale commits are worth *more*
than others.

### Exploratory

- **Dropping stale commits is worse than having no memory:** -0.007, [-0.013, -0.001].
- **Memory helps more further down the list.** Its gain is +0.015 [0.008, 0.022] at files@10, but +0.003
  [-0.008, 0.015] at files@1, where nothing can be concluded.
- **The lead over SweRank at files@1 is less certain:** +0.022 [0.005, 0.040] over issues, but the interval over projects
  includes zero.
- **The reader matters most:** removing it costs 0.032 [0.020, 0.045].

## The design results were higher

On the 22 design projects (leave one project out, [`history_design_*`](../2026-12-29/)), files@5 was 0.767 and memory
added 0.017. Here they are 0.689 and 0.008. The projects differ, and the model was chosen on the design projects. Only
the test counts as evidence.

## Limits

- Only files are ranked, not functions, and only in Python projects from SWE-bench.
- The baseline is the small SweRank embedding model reading 200 tokens per function. SweRank's larger models and its
  reranking step were not run. On 77 design issues, 512 tokens gave the same files@5 and about 0.02 more files@1.
- SweRank's training data may include some of these projects. That would help both SweRank and our reader.
- *Random dropped* is one random draw.
- Issues and fixes come from the past, so any of the pretrained models may have seen them.
- **Commit history as memory is not new.** *Improving Code Localization with Repository Memory* (arXiv 2510.01003)
  already does it, and we did not compare with it. The part that may be new is measuring what dropping stale memory
  costs, with the random control. We have read only search summaries of the closest papers.

## Files

- `history_test_summary.csv`, `history_test_paired.csv`: averages and comparisons, overall and by project.
- `history_test_per_task.csv`: every issue. `history_test_projects.csv`: the projects. `history_test_weights.json`: the models.
- `history_test_{rankers,differences,projects}` (`.png`, `.pdf`): the charts, drawn from these tables by
  `scripts/make_rank_figures.py results/2026-12-30/history_test`.

To rerun, build the inputs with the `scripts/build_*.py` scripts, then
`scripts/run_history.py design=<dir> test=<dir> repos=<dir> mode=test out=results/2026-12-30 id=history_test`.
