"""ECO over sentences with compact rendering: facility location whose costs are shared.

Same candidates, relevance and similarity as `eco_spans`; what changes is the price list. With a compact transcript
the first sentence of a session pays for its date line and the first sentence of a turn for its role tag, so greedy
divides each gain by the *marginal* cost given what is already open. Items that sit next to selected evidence become
cheap, which favours the surrounding sentences that make a fact readable.

Shared costs are not modular, so the 1/2(1-1/e) bound of systems/eco/select.py does not carry over: this is a
heuristic. `span_hybrid_compact` renders identically but fills in plain rank order; it is the control that says how
much of any gain is the rendering and how much the objective.
"""
from __future__ import annotations

import numpy as np

from core.compact import CompactCost, fill_compact
from core.context import header
from core.llm.tokenizer import get_tokenizer
from core.retrieval.spans import span_index, span_memory
from systems.eco.objective import build_objective


def select_shared(r: np.ndarray, sim: np.ndarray, cost: CompactCost, budget: float) -> list[int]:
    """Greedy facility location by gain per marginal token; stops when nothing that fits adds coverage."""
    n = sim.shape[1]
    cover, left, chosen, free = np.zeros(len(r)), float(budget), [], set(range(n))
    while free:
        margins = {i: cost.margin(i) for i in free}
        fits = [i for i in sorted(free) if margins[i] <= left]
        if not fits:
            break
        gains = r @ np.maximum(sim[:, fits] - cover[:, None], 0.0)
        k = int(np.argmax(gains / np.array([margins[i] for i in fits])))
        if gains[k] <= 0:
            break
        i = fits[k]
        left -= cost.add(i)
        cover = np.maximum(cover, sim[:, i])
        chosen.append(i)
        free.discard(i)
    return chosen


class ECOCompact:
    name = "ECO-compact"

    def __init__(self, services, top_k: int = 100, rel_tau: float = 2.0, sim_floor: float = 0.7,
                 pool_turns: int | None = None):
        self.services, self.top_k = services, top_k
        self.rel_tau, self.sim_floor, self.pool_turns = rel_tau, sim_floor, pool_turns

    def build_memory(self, q):
        return span_memory(q, self.services, pool_turns=self.pool_turns)

    def build_context(self, query, memory, token_budget, query_date=None):
        ix = span_index(memory, query, self.services)
        cand = [i for i, _ in ix.fused(query, self.top_k)]
        spans = [ix.spans[i] for i in cand]
        if not spans:
            return fill_compact([], ix.turns, token_budget, query_date)
        obj = build_objective(ix, cand, self.rel_tau, self.sim_floor, query)
        avail = max(token_budget - get_tokenizer().count(header(query_date)), 0)
        chosen = select_shared(obj.r, obj.sim, CompactCost(spans, ix.turns), avail)
        return fill_compact(spans, ix.turns, token_budget, query_date, chosen)
