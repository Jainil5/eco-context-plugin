"""Data views: which part of a LongMemEval haystack a system gets to choose from.

oracle: only the evidence sessions (`answer_session_ids`), as in LongMemEval's official oracle file. Tests
        context optimization under a budget without the search problem of a ~115K-token haystack.
full:   the whole haystack, with session ids blinded.

Why blinded: in the official file every evidence session id starts with `answer_` and no other id does (948 of 948
against 0 of 22,919). Systems render `session_id:turn` into the context, so on the full haystack the raw ids tell the
reader, and any LLM agent searching it, which sessions hold the answer. In the oracle view every session is an
evidence session, so the prefix separates nothing and archived oracle runs are unaffected; ids stay raw there to keep
them byte-identical.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace

from core.data.longmemeval import Question


def oracle_view(q: Question) -> Question:
    keep = set(q.evidence_session_ids)
    return replace(q, haystack=[t for t in q.haystack if t.session_id.split("#")[0] in keep])


def blind_ids(q: Question) -> Question:
    """The same question with every session id replaced by an opaque hash; evidence ids follow the renaming."""
    def new(sid: str) -> str:
        base, _, rep = sid.partition("#")
        return "s" + hashlib.sha1(base.encode()).hexdigest()[:8] + (f"#{rep}" if rep else "")

    def turn(tid: str) -> str:
        sid, _, idx = tid.rpartition(":")
        return f"{new(sid)}:{idx}"

    return replace(q, haystack=[replace(t, turn_id=turn(t.turn_id), session_id=new(t.session_id)) for t in q.haystack],
                   evidence_turn_ids=[turn(i) for i in q.evidence_turn_ids],
                   evidence_session_ids=[new(i) for i in q.evidence_session_ids])


def apply_view(q: Question, view: str) -> Question:
    if view == "full":
        return blind_ids(q)
    if view == "oracle":
        return oracle_view(q)
    raise ValueError(f"unknown view {view!r} (oracle | full)")
