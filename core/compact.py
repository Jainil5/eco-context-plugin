"""Compact rendering of selected sentences: say who and when once, not once per sentence.

The span systems render each sentence as `[answer_4be1b6b4_2:5] ...`, or with a full date header when it opens its
turn. On the dev split that header is 14.3 of the 37.8 tokens an average span costs: 38% of the budget is spent on
provenance the reader does not use. Here the same information is written as a transcript:

    # 2023-05-20
    user: first sentence second sentence … a later sentence of the same turn
    assistant: ...

One date line per session, one role tag per turn, `…` where sentences were left out. Turn ids stay in the trace, not
in the prompt. (That also stops the reader seeing LongMemEval's session ids, whose `answer_` prefix marks the gold
sessions; see core/data/views.py.)

Because headers are shared, the cost of a sentence depends on what is already selected: a second sentence of an open
turn costs only itself. `CompactCost` prices that margin, and is an upper bound on the rendered size.
"""
from __future__ import annotations

from datetime import datetime

from core.context import ContextResult, Span, header
from core.llm.tokenizer import get_tokenizer

GAP = " … "


def _session(s: Span) -> str:
    return s.turn_id.rsplit(":", 1)[0]


def _date_line(turn) -> str:
    return f"# {turn.session_date.strftime('%Y-%m-%d') if turn.session_date else 'unknown date'}"


def render(spans: list[Span], turns: list, query_date: datetime | None) -> str:
    """The selected spans in chronological order as a dated transcript."""
    lines, session, turn, prev = [], None, None, None
    for s in sorted(spans, key=lambda s: s.item.sort_key):
        t, pos = turns[s.turn_index], s.item.sort_key[-1]
        if _session(s) != session:
            lines.append(_date_line(t))
            session, turn = _session(s), None
        if s.turn_index != turn:
            lines.append(f"{t.role}: {s.text}")
            turn = s.turn_index
        else:
            lines[-1] += (" " if pos == prev + 1 else GAP) + s.text
        prev = pos
    return header(query_date) + "\n".join(lines)


class CompactCost:
    """Marginal token cost of adding each candidate span to the current selection."""

    def __init__(self, spans: list[Span], turns: list):
        tok = get_tokenizer()
        self.spans = spans
        self.own = [tok.count(" " + s.text) + 1 for s in spans]                    # +1 for a possible gap mark
        self.turn = [tok.count(f"{turns[s.turn_index].role}:") + 1 for s in spans]  # +1 for the newline
        self.sess = [tok.count(_date_line(turns[s.turn_index])) + 1 for s in spans]
        self.open_turns: set[int] = set()
        self.open_sessions: set[str] = set()

    def margin(self, i: int) -> int:
        s = self.spans[i]
        return (self.own[i] + (0 if s.turn_index in self.open_turns else self.turn[i])
                + (0 if _session(s) in self.open_sessions else self.sess[i]))

    def add(self, i: int) -> int:
        c = self.margin(i)
        self.open_turns.add(self.spans[i].turn_index)
        self.open_sessions.add(_session(self.spans[i]))
        return c


def fill_compact(spans: list[Span], turns: list, budget: int, query_date: datetime | None,
                 chosen: list[int] | None = None) -> ContextResult:
    """Keep `chosen` (indices into `spans`, in order of choice), then add the rest in rank order while they fit."""
    tok = get_tokenizer()
    if tok.count(header(query_date)) > budget:
        query_date = None
    cost, used, picked = CompactCost(spans, turns), tok.count(header(query_date)), []
    first = list(chosen or [])
    seen = set(first)
    for i in first + [i for i in range(len(spans)) if i not in seen]:
        if used + cost.margin(i) <= budget:
            used += cost.add(i)
            picked.append(i)
    context = render([spans[i] for i in picked], turns, query_date)
    n = tok.count(context)
    while n > budget and picked:                     # tokens can merge across a join; never exceed B
        picked.pop()
        context = render([spans[i] for i in picked], turns, query_date)
        n = tok.count(context)
    ids = list(dict.fromkeys(spans[i].turn_id for i in sorted(picked, key=lambda i: spans[i].item.sort_key)))
    return ContextResult(context=context, n_tokens=n, source_turn_ids=ids, verbatim_turn_ids=[],
                         trace={"rank_of_chosen": picked, "n_candidates": len(spans), "n_selected": len(picked),
                                "n_sessions_selected": len({_session(spans[i]) for i in picked})})
