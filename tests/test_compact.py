from datetime import datetime

import numpy as np
import pytest

from core.compact import CompactCost, fill_compact, render
from core.context import Services, header, span_units
from core.data.longmemeval import Question, Turn
from core.data.views import apply_view
from core.llm.cache import DiskCache
from core.llm.client import EmbeddingClient
from core.llm.cost import CostLogger, Pricing
from core.llm.tokenizer import count_tokens, get_tokenizer
from core.retrieval.spans import gate_turns
from systems import build_system
from systems.eco.compact import select_shared

D = datetime(2023, 5, 1)
WORDS = ["cat", "miso", "paris", "trip", "tea", "dog"]


class WordEmbed:
    model = "word-bag"

    def embed_documents(self, texts):
        return [[max(float(t.lower().count(w)), 0.01) for w in WORDS] for t in texts]


def haystack():
    say = [("answer_a", 1, "user", "My cat is named Miso and she is eight years old now. We adopted her from the shelter in town."),
           ("answer_a", 1, "assistant", "Miso is a lovely name for a cat, and eight is a great age. Does she like to play outside?"),
           ("b", 2, "user", "I am planning a trip to Paris in June with my sister. The tickets were cheaper than I expected."),
           ("b", 2, "assistant", "Paris is wonderful in June and the museums are open late. Tea rooms are a nice break in between."),
           ("c", 3, "user", "The dog next door keeps barking whenever I make tea. It has been going on for several weeks.")]
    seen: dict = {}
    out = []
    for sid, day, role, text in say:
        i = seen[sid] = seen.get(sid, -1) + 1
        out.append(Turn(f"{sid}:{i}", sid, D.replace(day=day), role, text, sid == "answer_a"))
    return out


@pytest.fixture
def services(tmp_path):
    log = CostLogger(tmp_path / "c.jsonl", Pricing({}))
    return Services(embedder=EmbeddingClient(WordEmbed(), DiskCache(tmp_path / "c.sqlite"), log))


@pytest.fixture
def q():
    return Question("q1", "multi-session", "What is my cat called and where is my trip?", datetime(2023, 6, 1),
                    "Miso, Paris", haystack(), ["answer_a:0"], evidence_session_ids=["answer_a"])


def test_render_says_date_and_role_once_and_marks_gaps():
    turns = [Turn("s:0", "s", D, "user", "", None)]
    turns[0].text = " ".join(f"This is sentence number {w}, long enough to stand alone." for w in ("one", "two", "three"))
    spans = span_units(turns, get_tokenizer())
    full = render(spans, turns, None)
    assert full.count("2023-05-01") == 1 and full.count("user:") == 1 and "…" not in full
    assert "…" in render([spans[0], spans[2]], turns, None)
    assert "s:0" not in full                                     # no ids in the prompt


def test_priced_cost_bounds_the_rendered_size():
    turns = haystack()
    spans = span_units(turns, get_tokenizer())
    rng = np.random.default_rng(0)
    for _ in range(50):
        pick = rng.permutation(len(spans))[:rng.integers(1, len(spans) + 1)]
        cost = CompactCost(spans, turns)
        total = sum(cost.add(int(i)) for i in pick) + count_tokens(header(D))
        assert count_tokens(render([spans[i] for i in pick], turns, D)) <= total


def test_second_sentence_of_an_open_turn_is_cheaper():
    turns = haystack()
    spans = span_units(turns, get_tokenizer())
    cost = CompactCost(spans, turns)
    before = cost.margin(1)
    assert spans[0].turn_index == spans[1].turn_index
    cost.add(0)
    assert cost.margin(1) < before


def test_selection_respects_budget_and_covers_two_topics():
    turns = haystack()
    spans = span_units(turns, get_tokenizer())
    n = len(spans)
    r = np.full(n, 0.01)
    paris = next(i for i, s in enumerate(spans) if "Paris" in s.text)
    r[0], r[1], r[paris] = 1.0, 0.9, 0.8
    sim = np.eye(n)
    sim[0, 1] = sim[1, 0] = 1.0                                  # sentence 1 only repeats sentence 0
    chosen = select_shared(r, sim, CompactCost(spans, turns), 70)
    assert paris in chosen and not {0, 1} <= set(chosen)
    cost = CompactCost(spans, turns)
    assert sum(cost.add(i) for i in chosen) <= 70


@pytest.mark.parametrize("name", ["eco_compact", "span_hybrid_compact"])
@pytest.mark.parametrize("budget", [5, 40, 90, 400])
@pytest.mark.parametrize("pool", [None, 2])
def test_systems_never_exceed_the_budget(services, q, name, budget, pool):
    m = build_system(name, services, pool_turns=pool)
    res = m.build_context(q.question, m.build_memory(q), budget, q.question_date)
    assert res.n_tokens == count_tokens(res.context) <= budget
    assert "answer_a" not in res.context


def test_empty_pool():
    assert fill_compact([], [], 50, D).source_turn_ids == []


def test_gate_keeps_order_and_the_matching_turn():
    turns = haystack()
    kept = gate_turns(turns, "trip to Paris", 2)
    assert len(kept) == 2 and [t.turn_id for t in kept] == sorted(t.turn_id for t in kept)
    assert "b:0" in [t.turn_id for t in kept]
    assert gate_turns(turns, "x", 99) is turns


def test_full_view_hides_the_gold_label_in_session_ids(q):
    full = apply_view(q, "full")
    assert not any("answer" in t.turn_id or "answer" in t.session_id for t in full.haystack)
    gold = [t.text for t in full.haystack if t.turn_id in full.evidence_turn_ids]
    assert gold == [q.haystack[0].text]                          # labels still point at the same turn
    assert len({t.turn_id for t in full.haystack}) == len(q.haystack)
    assert full.evidence_session_ids == [full.haystack[0].session_id]
