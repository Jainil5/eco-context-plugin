"""Span-level candidate index: sentence-sized renderings of the haystack, retrieved by BM25 + dense.

The comparison this repo makes is about *what a budget buys*. Turn and span granularity are two answers to that
question, so they need the same retrieval stack and the same selectors on top: this module builds the shared
index, and systems/baselines/span.py plus systems/eco/spans.py put different selectors on it.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.context import Span, span_units
from core.llm.tokenizer import get_tokenizer
from core.retrieval.bm25 import BM25Index
from core.retrieval.dense import DenseIndex
from core.retrieval.rrf import rrf


@dataclass
class SpanIndex:
    qid: str
    turns: list
    spans: list[Span]
    bm25: BM25Index
    dense: DenseIndex

    def fused(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """RRF over BM25 and dense span rankings, best first, truncated to top_k spans."""
        b = [i for i, _ in self.bm25.rank(query)]
        d = [i for i, _ in self.dense.rank(query, self.qid)]
        return rrf([b, d])[:top_k]


def build_span_index(turns, services, qid: str, min_tokens: int = 8) -> SpanIndex:
    """One BM25 + dense key per span, over the span's raw sentence text (no date/role header)."""
    spans = span_units(turns, get_tokenizer(), min_tokens=min_tokens)
    texts = [s.text for s in spans] or [""]
    return SpanIndex(qid=qid, turns=turns, spans=spans, bm25=BM25Index(texts),
                     dense=DenseIndex(texts, services.embedder, qid=qid))


def gate_turns(turns: list, query: str, k: int) -> list:
    """The k turns BM25 ranks highest for the query, in their original order.

    First stage for the full haystack (~500 turns, ~115K tokens): sentences are split and embedded only inside the
    turns that survive, so no sentence vectors have to be stored for the rest of the history.
    """
    if len(turns) <= k:
        return turns
    keep = sorted(i for i, _ in BM25Index([t.text for t in turns]).rank(query)[:k])
    return [turns[i] for i in keep]


def span_memory(q, services, min_tokens: int = 8, pool_turns: int | None = None) -> dict:
    """Memory of a span system: the full span index, or just the turns when a query-time gate builds it later."""
    if pool_turns is None:
        return {"qid": q.qid, "index": build_span_index(q.haystack, services, q.qid, min_tokens)}
    return {"qid": q.qid, "turns": q.haystack, "pool_turns": pool_turns, "min_tokens": min_tokens, "by_query": {}}


def span_index(memory: dict, query: str, services) -> SpanIndex:
    if "index" in memory:
        return memory["index"]
    if query not in memory["by_query"]:
        turns = gate_turns(memory["turns"], query, memory["pool_turns"])
        memory["by_query"][query] = build_span_index(turns, services, memory["qid"], memory["min_tokens"])
    return memory["by_query"][query]
