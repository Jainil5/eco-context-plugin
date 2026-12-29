# Does repairing stale memory help an agent fix bugs? (2026-12-28)

**No measurable benefit.** Over 59 SWE-bench Verified tasks, an agent given
repaired memories (ECO-locate) fixed as many bugs as one whose stale memories
were dropped: 14 each. With stale memories kept as they are, or with no memory
at all, it fixed 13. The registered claim is **not supported**.

The sample can only show differences of about 15 points or more, so this does
not prove that memory has no effect.

## Setup

The rule and settings were committed before the run, in `configs/agent.yaml`.

- **Tasks:** 60 issues marked "<15 min fix" from django, sympy, sphinx and
  scikit-learn. Each has an earlier fix in a file that the real fix changes.
- **Agent:** `gpt-oss-20b` (4-bit, on CPU), temperature 0, up to 7 search or
  open calls and then 4 turns to edit. It cannot run code.
- **Arms:** no memory; *keep* (stale memories shown as stored); *drop* (stale
  memories removed); *repair* (ECO-locate). The three memories share one
  compact format and a 500-token budget. Repair also selects memories
  differently, so the test is of ECO-locate as a whole.
- **Grading:** the official SWE-bench tests, `swebench` 4.1.0.

## Results

| Arm | Bugs fixed | Edited a right file | Opened a right file | Memory named a right file |
|---|---|---|---|---|
| none | 0.220 | 0.695 | 0.831 | - |
| keep | 0.220 | 0.678 | 0.864 | 0.525 |
| drop | 0.237 | 0.644 | 0.848 | 0.305 |
| repair | 0.237 | 0.610 | 0.881 | 0.542 |

"Right file" means a file that the real fix changed.

| Registered comparison, repair minus drop | Difference | 95% CI | Better / worse |
|---|---|---|---|
| Primary: bugs fixed | 0.000 | [-0.102, 0.085] | 4 / 4 |
| Mechanism: edited a right file | -0.034 | [-0.136, 0.068] | 4 / 6 |

Every other contrast (exploratory) also has an interval that includes 0; see
`agent_main_paired.csv`. Repair has the lowest rate of editing a right file. The
gap to no memory is -0.085 [-0.203, 0.034], so it could be chance, but it does
not point in ECO's favour.

Memory was not free: the memory arms read 32-36% more prompt tokens per task
than no memory.

## A possible reason (exploratory, not tested)

Without memory, the agent already opened a right file in 50 of the 60 tasks.
ECO-locate's strength is pointing at the right file, so there was little left
to gain. On the other 10 tasks, repair led it to a right file in 5, keep in 3
and drop in 2, but the fixes were 1, 2 and 2. That is far too few to conclude
from, and the group was chosen after seeing the results.

## Checks

- **Grader:** the official fixes pass on 58 of the 60 tasks. The two that fail
  (`sphinx-8475`, `sphinx-10435`) were solved by no arm. Without them the
  primary result is still 0.000, [-0.103, 0.103].
- **Excluded task:** `sphinx-8475` is left out of the tables, as registered,
  because the tests timed out for keep and repair. Counted as unsolved, the
  primary result is 0.000, [-0.083, 0.083], over 60 tasks.

## What happened along the way

- A first test run was stopped after 11 tasks: the edit tool refused most edits
  over formatting. The tool was fixed for all arms, those 11 tasks and the 12th,
  already started, were left out, and the rule was registered again.
- After 6 tasks of this run it crashed: the model wrote a tool call the server
  could not parse. Such a call now costs one turn, in every arm. The 6 finished
  tasks had none, so they stand; the task that crashed was rerun whole. This
  was changed before any grading.

## Limits

- One small model, one run per task and arm, and easy tasks.
- The agent could not run tests, and fixed only about 1 in 4 bugs in any arm.
- Tasks were chosen to have a relevant past fix, so ordinary issues would
  probably gain less from memory, not more.

## What this means for the paper

- Still supported, from `results/2026-12-27/`: stale memories are worth keeping
  for *finding* the right code, and ECO-locate finds it better at small budgets.
- Not supported: that ECO-locate, or memory at all, makes an agent fix more bugs.

## Files

- `agent_main_{summary,paired,per_task}.csv`: the tables.
- `raw/tasks.jsonl`: the 60 tasks with each arm's memory text.
- `raw/agent.jsonl`: each run's patch, files opened and edited, and tool log.
- `raw/grades.json`: the test verdict for each distinct patch.
- `raw/official_fix_check.json`: the grader check.
