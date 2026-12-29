# Results, 2026-12-27

> **Update, 2026-12-29:** with a code-search baseline added, keeping stale memories still beats dropping them, but
> repairing them adds nothing. See [`results/2026-12-29/README.md`](../2026-12-29/README.md).

New round. The archive in `results/tables/` is untouched. No LLM was called anywhere here, so nothing below is answer
accuracy or task success; those need a reader or agent model. The agent run followed in `results/2026-12-28/`.

## 1. Past fixes as agent memory (the paper's setting)

1,652 SWE-bench instances from four repositories never used for tuning (sphinx, scikit-learn, sympy, django). Each
real fix becomes an *experience* once its code has landed in git history; each later issue is a *task*. A task counts
when some earlier experience touches one of its files (1,291 do). Rule and settings were committed before the run
(`configs/replay.yaml`, commit "feat(coding,eco): replay of real fixes...").

![Recall against context budget](replay_test.png)

| Policy | files@5, B=500 | files@5, B=1000 | functions, B=500 | functions, B=1000 | outdated code lines shown, B=500 |
|---|---|---|---|---|---|
| **ECO-locate (ours)** | **0.495** | **0.502** | 0.145 | **0.197** | 0% (by construction) |
| Compact + repair, plain rank order | 0.475 | 0.501 | **0.159** | 0.195 | 0% (by construction) |
| Compact, no repair | 0.459 | 0.500 | 0.141 | 0.185 | 14.0% |
| Relevance only | 0.341 | 0.447 | 0.101 | 0.139 | 10.8% |
| Relevance + hard gate (V = 1) | 0.238 | 0.316 | 0.055 | 0.075 | 0.4% |
| Paper's Algorithm 1 | 0.104 | 0.117 | 0.009 | 0.015 | 0.2% |
| Most-fixed files, no memory | 0.200 | 0.200 | 0 | 0 | - |

*files@5*: share of the truly changed files among the first five files the context names. *functions*: share of the
truly changed functions and classes it names.

**Primary claim: passed.** ECO-locate minus relevance-only: files@5 +0.153 [+0.134, +0.174] at B=500 and +0.055
[+0.038, +0.072] at B=1000; functions +0.044 [+0.033, +0.056] and +0.057 [+0.046, +0.070].

**H1 of the paper: refuted on its retrieval half.** The hard validity gate lowers files@5 by 0.103 [0.081, 0.124] and
0.131 [0.107, 0.155]. The same direction holds in each of the four repositories.

**Why: outdated experiences are the more useful ones.** Among a task's ten most relevant experiences, one whose code
has changed touches a truly changed file 15.3% of the time, one whose code is intact 11.2%: ratio 1.37 [1.25, 1.51];
1.29 [1.16, 1.43] among single-file fixes, the fairer comparison. Code that keeps changing is where the next bug is.
Exploratory, and not universal: scikit-learn shows no difference and sympy's single-file interval includes 1
(`*_stale_value_test.csv`).

What does **not** hold, or is weaker than it looks:

- **Most of the gain is the compact rendering** (title, location, introduced lines, instead of full diffs): 0.341 to
  0.459 at B=500. Repair adds +0.015 [+0.004, +0.026] on files@5 and +0.018 on functions at B=500. The location
  objective adds +0.020 [+0.005, +0.034] on files@5 at B=500 but costs 0.014 on functions there.
- **From B=2000 the files@5 advantage over plain relevance is gone** (-0.004, then -0.014 [-0.028, -0.000] at 4000).
  The function-level advantage stays (+0.049 at both).
- **Plain file recall must not be used as a headline.** A list of often-fixed paths reaches 0.64 to 0.94 with no
  memory at all. It is in the tables for that reason.
- The paper's algorithm is run with T = 1, F = 1 and neutral necessity, because every experience here is a bug fix
  and no agent runs. Dividing utility by length then favours short experiences over relevant ones; that, more than
  the gate, is why it trails relevance-only retrieval.
- Naming the right place is not solving the issue. REM (arXiv 2610.27377, abstract-level reading only) reports that recalled
  experience can leave the resolved rate unchanged.

## 2. LongMemEval-S: compact transcript rendering

Test split, oracle view, 376 answerable questions, rule registered in `configs/compare.yaml` after dev. The sentence
systems spent 38% of their budget on per-sentence headers; `core/compact.py` writes date and role once instead.

| System | gold content B=250 | B=500 | B=1000 | answer present B=250 | B=500 | B=1000 |
|---|---|---|---|---|---|---|
| ECO-compact | 0.393 | **0.523** | **0.656** | 0.483 | 0.520 | **0.566** |
| Rank order, compact (control) | **0.397** | 0.519 | 0.650 | **0.489** | **0.524** | 0.561 |
| ECO-spans (October) | 0.337 | 0.445 | 0.586 | 0.475 | 0.517 | 0.551 |
| Rank order, old rendering | 0.336 | 0.445 | 0.580 | 0.479 | 0.517 | 0.551 |
| BM25, whole turns | 0.615 | 0.743 | 0.816 | 0.432 | 0.504 | 0.540 |

**Primary claim: passed.** ECO-compact delivers more gold evidence than ECO-spans at the same budget: +0.056
[+0.045, +0.068], +0.078 [+0.065, +0.091] and +0.070 [+0.058, +0.083], and never lowers answer presence.

**The objective gets no credit.** Plain rank order with the same rendering is as good at every budget. Answer presence,
the measure closest to what a reader needs, moves significantly only at B=1000 (+0.016 [+0.003, +0.031]). Whole-turn
BM25 still scores higher on gold content, because including a turn credits all of its sentences.

### Whole history (~115K tokens), ids blinded, dev, n = 94, exploratory

Only the 50 turns BM25 ranks highest are split into sentences and embedded. That is 10.5% of the history's tokens and
keeps 90.4% of the gold turns (`scripts/gate_recall.py`), so no vectors need to be stored for the rest.

| System | answer present B=250 | B=500 | B=1000 | gold content B=500 |
|---|---|---|---|---|
| ECO-compact | 0.452 | 0.505 | 0.543 | **0.404** |
| Rank order, compact | 0.457 | 0.500 | 0.543 | 0.401 |
| ECO-spans | **0.473** | **0.527** | 0.537 | 0.381 |
| Rank order, old rendering | 0.457 | 0.511 | **0.548** | 0.385 |
| BM25, whole turns | 0.362 | 0.431 | 0.489 | 0.675 |

Sentence systems hold nearly the answer presence they have when handed only the evidence sessions, and all beat
whole-turn BM25. The compact rendering again carries more gold content (+0.041, +0.022, +0.035 over ECO-spans, every CI
above zero) but **does not raise answer presence here** (-0.021, -0.021, +0.005, no CI excluding zero).

## Two problems found on the way

- **Label leak in full-history runs.** Every gold session id in LongMemEval starts with `answer_`, no other does
  (948/948 against 0/22,919), and contexts print the id. Oracle-view runs, which is everything headlined so far, are
  unaffected; the n=8 full-view probes of 2026-10-24 are not clean. Ids are now blinded in the full view.
- **38% of the sentence systems' budget was headers** (14.3 of 37.8 tokens per sentence on dev).

## Reproduce

```bash
uv sync --extra onnx && uv pip install pyarrow
export ECO_TABLES=results/2026-12-27 ECO_ONNX_DIR=<nomic-embed-text-v1.5 onnx dir>   # or use Ollama
python scripts/build_coding_bench.py swebench=<SWE-bench test.parquet> repos=<dir of bare clones>
python scripts/run_replay.py split=test repos=<dir of bare clones>
python scripts/stale_value.py
python scripts/run_compare.py compare.split=test "budgets=[250,500,1000]" \
  "compare.systems=[bm25,eco_spans,span_hybrid,span_hybrid_compact,eco_compact]"
```

This machine reproduces the archived run `20261022-112348` to within 0.0053 on every shared cell
(`scripts/bridge_check.py`), so old and new tables can be read side by side.
