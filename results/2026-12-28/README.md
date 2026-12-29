# Agent experiment (in progress)

This folder will hold the results of the registered agent run
(`configs/agent.yaml`): 60 SWE-bench Verified tasks, four memory arms each.

**Status: all 60 tasks run and graded; write-up to follow.** A check that the
official fixes pass in this grading setup is still running. So far there is no
measurable difference between the arms: tables in `agent_main_*.csv`.

- `raw/agent.jsonl`: one line per task and arm, with the patch, files opened and
  edited, and the full tool log.

## Changes made during the run

- After 6 tasks the run crashed: the model wrote a tool call the server could
  not parse. Such a call now costs the agent one turn, in every arm. The 6
  finished tasks had none, so they stand; the task that crashed is rerun whole.
