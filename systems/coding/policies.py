"""Context policies for the replay: which past fixes a coding agent is shown, and how each one is rendered.

Three ways to treat an experience whose code has changed since it was written:
  ignore    show it as stored (relevance-only retrieval)
  gate      drop it when V < theta (the paper's hard gate, Section VIII)
  refresh   repair it: keep the lesson, point at where the code lives now, drop only the code lines that are gone

and two renderings: `diff` (title + full hunks) and `pointer` (title + path :: entity + the lines the fix introduced).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.llm.tokenizer import get_tokenizer
from systems.coding.state import FileState, parse_patch
from systems.eco.select import select


@dataclass
class Experience:
    id: str
    issue: str
    patch: str
    entities: dict[str, str]                       # "path::name" -> text right after the fix
    files: list = field(default_factory=list)      # parsed FilePatch list

    def __post_init__(self):
        self.files = parse_patch(self.patch)

    @property
    def title(self) -> str:
        return next((l.strip() for l in self.issue.splitlines() if l.strip()), "")[:200]

    @property
    def paths(self) -> list[str]:
        return [f.path for f in self.files]


def _current(line: str, st: FileState | None) -> bool:
    return not line.strip() or (st is not None and line.strip() in st.lines)


def reanchor(path: str, names: list[str], tree_paths, state_of) -> str | None:
    """Where a moved file went: the same file name elsewhere that still defines most of the entities (at least one)."""
    base = path.rsplit("/", 1)[-1]
    best = max(((sum(n in state_of(p).entities for n in names), -len(p), p) for p in tree_paths
                if p.rsplit("/", 1)[-1] == base), default=(0, 0, None))
    return best[2] if best[0] > 0 else None


def render(e: Experience, style: str, refresh: bool, state_of, tree_paths=()) -> tuple[str, int, int, list[str]]:
    """(text, code lines shown that claim to describe the current code, how many are no longer true, files named).

    Removed (`-`) lines are history by construction and are counted in neither number.
    """
    out, shown, stale, paths = [f"Past issue: {e.title}"], 0, 0, []
    names: dict[str, list[str]] = {}
    for key in e.entities:
        p, n = key.split("::", 1)
        names.setdefault(p, []).append(n)
    for f in e.files:
        path, st = f.path, state_of(f.path)
        if refresh and st is None:
            moved = reanchor(f.path, names.get(f.path, []), tree_paths, state_of)
            if moved:
                path, st = moved, state_of(moved)
        paths.append(path)
        where = ", ".join(n for n in names.get(f.path, []) if not n.startswith("<module>"))
        gone = refresh and st is None
        out.append(f"Fixed in {path}" + (f" :: {where}" if where else "") + (" (file since removed)" if gone else ""))
        body = [l for _, ls in f.hunks for l in ls] if style == "diff" else ["+" + l for l in f.added()]
        for l in body:
            claims_current = l[:1] != "-" and l.strip(" +") != ""
            ok = _current(l[1:], st)
            if refresh and claims_current and not ok:
                continue
            if style == "pointer" and not l[1:].strip():
                continue
            out.append(l)
            shown += claims_current
            stale += claims_current and not ok
    return "\n".join(out), shown, stale, paths


@dataclass(frozen=True)
class Policy:
    style: str = "diff"
    refresh: bool = False
    gate: float | None = None                      # drop experiences with V < gate
    select: str = "topk"                           # topk | recent | paper | cover | locate
    tau: float = 2.0                               # locate: rank decay of an experience's vote
    entity_share: float = 0.3                      # locate: demand mass on functions / classes, the rest on files


POLICIES = {
    "recent": Policy(select="recent"),
    "relevance": Policy(),                         # hybrid BM25 + dense top-k, stored diffs
    "relevance+gate": Policy(gate=1.0),
    "relevance+gate.5": Policy(gate=0.5),
    "paper": Policy(select="paper", gate=1.0),     # Eq. (utility) + redundancy-penalized greedy, Algorithm 1
    "paper-no-gate": Policy(select="paper"),
    "relevance+refresh": Policy(refresh=True),
    "pointer": Policy(style="pointer"),            # control: compact rendering, stale lines left in
    "pointer+gate": Policy(style="pointer", gate=1.0),      # agent experiment: drop stale, same rendering
    "pointer+refresh": Policy(style="pointer", refresh=True),
    "recent-pointer+refresh": Policy(style="pointer", refresh=True, select="recent"),   # control: no relevance
    "eco-refresh": Policy(style="pointer", refresh=True, select="cover"),
    "eco-locate": Policy(style="pointer", refresh=True, select="locate"),
}


def location_demand(order: list[int], places: list[tuple[set, set]], tau: float, entity_share: float):
    """Demand rows for `locate`: every file and entity any candidate points at, weighted by the candidates' votes.

    An experience votes for its locations with exp(-rank / tau), whether or not its code is still current: that a fix
    was needed there is history and does not go stale. Returns (weights, coverage matrix rows x candidates).
    """
    vote = np.exp(-np.arange(len(order)) / tau)
    w_all, m_all = [], []
    for kind, share in ((0, 1 - entity_share), (1, entity_share)):
        names = {n: k for k, n in enumerate(dict.fromkeys(n for i in order for n in sorted(places[i][kind])))}
        if not names or share == 0:
            continue
        m = np.zeros((len(names), len(order)))
        for c, i in enumerate(order):
            for n in places[i][kind]:
                m[names[n], c] = 1.0
        w = m @ (vote / np.maximum(m.sum(0), 1))   # a fix that touched many places splits its vote
        w_all.append(share * w / w.sum())
        m_all.append(m)
    return np.concatenate(w_all), np.vstack(m_all)


def choose(p: Policy, order: list[int], rel: np.ndarray, sim: np.ndarray, valid: np.ndarray, cost: np.ndarray,
           budget: int, places: list[tuple[set, set]] | None = None, lam: float = 0.0, tau: float = 2.0,
           floor: float = 0.7) -> list[int]:
    """Indices to include, first chosen first. `order` is the fused ranking, `rel` the paper's R in [0, 1]."""
    ok = [i for i in order if p.gate is None or valid[i] >= p.gate]
    if p.select in ("topk", "recent"):
        out, used = [], 0
        for i in ok:
            if used + cost[i] <= budget:
                out.append(i)
                used += cost[i]
        return out
    if p.select == "paper":
        # wR = wT = wN = wF = 1/4. In this benchmark every experience is a diagnosed bug fix and no agent is run, so
        # T = 1, F = 1 and the necessity term sits at its neutral 1/2: U = (R + 1 + 1/2 + R) / 4 behind the gate.
        u, out, used, red, left = (2 * rel + 1.5) / 4, [], 0, np.zeros(len(rel)), set(ok[:100])
        while left:
            fit = [i for i in sorted(left) if used + cost[i] <= budget]
            if not fit:
                break
            g = np.array([(u[i] - lam * red[i]) / cost[i] for i in fit])
            if g.max() <= 0:
                break
            i = fit[int(g.argmax())]
            out.append(i)
            used += cost[i]
            red += sim[:, i]
            left.discard(i)
        return out
    cand = ok[:100]
    if not cand:
        return []
    if p.select == "locate":
        r, s = location_demand(cand, places, p.tau, p.entity_share)
    else:
        s = np.clip((sim[np.ix_(cand, cand)] - floor) / (1 - floor), 0, None)
        np.fill_diagonal(s, 1.0)
        r = np.exp(-np.arange(len(cand)) / tau)
    picked, _ = select(r, s, np.ones(len(cand)), cost[cand].astype(float), budget)
    out = [cand[j] for j in picked]
    used, have = sum(cost[i] for i in out), set(out)
    for i in cand:                                 # coverage saturates; spend what is left in rank order
        if i not in have and used + cost[i] <= budget:
            out.append(i)
            used += cost[i]
    return out


def token_cost(text: str) -> int:
    return get_tokenizer().count(text) + 2         # blank line between experiences
