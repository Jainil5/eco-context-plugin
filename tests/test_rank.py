import numpy as np
import pytest

from systems.coding.codesearch import CodeSearch, code_terms, follow, mentions
from systems.coding.rank import file_features, fit, fn_features, log_softmax

BLOBS = {"1": "def parse_header(raw):\n    return raw.split(':')\n\n\nclass Cookie:\n    def expire(self):\n        self.age = 0\n",
         "2": "def draw_axis(ax):\n    ax.plot()\n", "3": "def test_parse_header():\n    parse_header('x')\n"}
TREE = {"web/http.py": "1", "plot/axis.py": "2", "tests/test_http.py": "3"}


@pytest.fixture
def cs():
    c = CodeSearch()
    c.at(TREE, BLOBS.get)
    return c


def test_terms_split_identifiers_and_keep_the_whole():
    t = code_terms("def parseHTTPHeader(my_value)")
    assert {"parsehttpheader", "parse", "http", "header", "my_value", "value"} <= set(t) and "def" not in t


def test_search_ranks_the_right_file_and_function_and_ignores_tests(cs):
    f, fn = cs.search("Cookie does not expire")
    assert max(f, key=f.get) == "web/http.py" and "tests/test_http.py" not in f
    assert fn["web/http.py"]["Cookie.expire"] > fn["web/http.py"]["parse_header"] == 0


def test_index_follows_the_commit(cs):
    cs.at({"web/http.py": "2"}, BLOBS.get)
    assert set(cs.files) == {"web/http.py"} and cs.files["web/http.py"].names == ["draw_axis"]


def test_mentions(cs):
    spelled, named = mentions("Traceback: web/http.py line 3, in parse_header", cs.files)
    assert spelled == {"web/http.py": 1.0, "plot/axis.py": 0.0} and named["web/http.py"] == {"parse_header"}
    assert mentions("import web.http fails", cs.files)[0]["web/http.py"] == 1.0
    assert mentions("the web.https module", cs.files)[0]["web/http.py"] == 0.0


COLS = ["bm25_file", "bm25_best_fn", "path_spelled", "names_named", "size", "vote_intact", "vote_part", "vote_gone",
        "simi_intact", "simi_stale", "moved_part", "moved_gone", "fixes_intact", "fixes_stale", "recent_intact",
        "recent_stale", "drop_vote", "drop_recent"]
FC = {c: i for i, c in enumerate(COLS)}


def table(**rows):
    X = np.zeros((2, len(COLS)))
    for c, v in rows.items():
        X[:, FC[c]] = v
    return X


def test_columns_match_the_feature_builder():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_rank_features import FILE_COLS
    assert FILE_COLS == COLS


def test_each_treatment_sees_only_its_own_memories():
    intact, stale, moved = table(vote_intact=[0, 1], drop_vote=[0, 1]), table(vote_gone=[0, 1], simi_stale=[0, 1]), table(moved_gone=[0, 1])

    def sees(X, kind):
        return bool(file_features(X, FC, kind, code=False)[0].any())
    assert all(sees(intact, k) for k in ("keep", "drop", "repair", "trust"))
    assert [sees(stale, k) for k in ("keep", "drop", "repair", "trust")] == [True, False, True, True]
    assert [sees(moved, k) for k in ("keep", "drop", "repair", "trust")] == [False, False, True, True]
    X = table(bm25_file=[1, 2], vote_intact=[0, 1], simi_stale=[1, 0], fixes_stale=[1, 0], recent_stale=[1, 0])
    assert np.array_equal(file_features(X, FC, "none")[0], file_features(table(bm25_file=[1, 2]), FC, "none")[0])


def test_fit_finds_the_informative_feature():
    rng, G = np.random.default_rng(0), []
    for _ in range(60):
        X = rng.random((20, 3))
        G.append((X, np.arange(20) == X[:, 1].argmax(), 1.0))
    w = fit(G)
    assert w[1] > 5 * abs(w[0]) and w[1] > 5 * abs(w[2])
    assert abs(np.exp(log_softmax(G[0][0] @ w)).sum() - 1) < 1e-9


def test_function_features_drop_uses_reranked_votes():
    nc = {c: i for i, c in enumerate(["bm25_fn", "named", "is_class", "size", "vote_intact", "vote_part", "vote_gone", "drop_vote", "moved_vote"])}
    F = np.array([[1, 0, 0, 1, .2, .3, .5, .7, .4]])
    vote = lambda k: dict(zip(*reversed([fn_features(F, nc, np.zeros(1), k)[0][0], fn_features(F, nc, np.zeros(1), k)[1]])))["vote"]  # noqa: E731
    assert vote("drop") == pytest.approx(.7) and vote("keep") == pytest.approx(1.0) and vote("repair") == pytest.approx(1.4)


def test_follow_renamed_and_split_files():
    c = CodeSearch()
    c.at({"m/_logistic.py": "a", "m/impute/_base.py": "b", "x/new.py": "c", "x/other.py": "2"},
         {"a": "def fit():\n    pass\n", "b": "class Imputer:\n    pass\n", "c": "def one():\n    pass\n\n\ndef two():\n    pass\n", "2": BLOBS["2"]}.get)
    assert follow("m/logistic.py", ["fit"], c.files) == "m/_logistic.py"
    assert follow("m/logistic.py", [], c.files) == "m/_logistic.py"
    assert follow("m/impute.py", ["Imputer"], c.files) == "m/impute/_base.py"
    assert follow("old/place.py", ["one", "two"], c.files) == "x/new.py"
    assert follow("old/place.py", ["one"], c.files) is None and follow("old/place.py", ["one", "gone"], c.files) is None
