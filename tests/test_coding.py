import subprocess

import numpy as np
import pytest

from systems.coding.policies import POLICIES, Experience, choose, location_demand, reanchor, render, token_cost
from systems.coding.state import apply_patch, file_state, parse_patch, validity

OLD = "import os\n\n\ndef a():\n    return 1\n\n\nclass C:\n    def m(self):\n        x = 1\n        return x\n"
PATCH = """diff --git a/pkg/mod.py b/pkg/mod.py
--- a/pkg/mod.py
+++ b/pkg/mod.py
@@ -8,4 +8,5 @@ def a():
 class C:
     def m(self):
         x = 1
-        return x
+        y = x + 1
+        return y
diff --git a/tests/test_mod.py b/tests/test_mod.py
--- a/tests/test_mod.py
+++ b/tests/test_mod.py
@@ -1,1 +1,1 @@
-a
+b
"""


@pytest.fixture
def exp():
    fp = parse_patch(PATCH)[0]
    new, touched = apply_patch(OLD, fp)
    ents = {f"{fp.path}::{n}": t for n, t in file_state(new).touched_entities(touched).items()}
    return Experience("i1", "m returns the wrong value\ndetails", PATCH, ents), new


def test_patch_applies_and_finds_the_innermost_entity(exp):
    e, new = exp
    assert "y = x + 1" in new and "return x\n" not in new
    assert e.paths == ["pkg/mod.py"]                       # test files are not experience
    assert list(e.entities) == ["pkg/mod.py::C.m"]


def test_patch_that_does_not_match_is_refused():
    assert apply_patch(OLD.replace("x = 1", "x = 2"), parse_patch(PATCH)[0]) is None


def test_validity_follows_content_not_position(exp):
    e, new = exp
    ents = {tuple(k.split("::", 1)): v for k, v in e.entities.items()}
    assert validity(ents, lambda p: file_state(new)) == 1.0
    assert validity(ents, lambda p: file_state("# moved down\n\n" + new)) == 1.0
    assert validity(ents, lambda p: file_state(new.replace("x + 1", "x + 2"))) == 0.0
    assert validity(ents, lambda p: None) == 0.0


def test_refresh_drops_only_the_lines_that_are_gone(exp):
    e, new = exp
    now = file_state(new.replace("y = x + 1", "y = x + 2"))
    stored, shown, stale, _ = render(e, "pointer", False, lambda p: now)
    assert "y = x + 1" in stored and (shown, stale) == (2, 1)
    fixed, shown, stale, paths = render(e, "pointer", True, lambda p: now)
    assert "y = x + 1" not in fixed and "return y" in fixed and (shown, stale) == (1, 0)
    assert "C.m" in fixed and "wrong value" in fixed and paths == ["pkg/mod.py"]


def test_moved_file_is_reanchored(exp):
    e, new = exp
    st = {"src/pkg/mod.py": file_state(new), "other/mod.py": file_state("z = 1\n")}
    assert reanchor("pkg/mod.py", ["C.m"], st, st.get) == "src/pkg/mod.py"
    text, _, _, paths = render(e, "pointer", True, st.get, st)
    assert paths == ["src/pkg/mod.py"] and "src/pkg/mod.py :: C.m" in text and "return y" in text
    assert reanchor("pkg/mod.py", ["gone"], st, st.get) is None


def test_location_votes_accumulate_across_experiences():
    places = [({"a.py"}, {"a.py::f"}), ({"b.py"}, {"b.py::g"}), ({"b.py"}, {"b.py::h"})]
    w, m = location_demand([0, 1, 2], places, tau=10.0, entity_share=0.0)
    assert m.shape == (2, 3) and w.sum() == pytest.approx(1)
    assert w[1] > w[0]                                     # two votes for b.py outweigh the top-ranked one for a.py


@pytest.mark.parametrize("name", list(POLICIES))
def test_every_policy_respects_the_budget_and_the_gate(name):
    rng = np.random.default_rng(1)
    n = 30
    v = rng.normal(size=(n, 8)) + 1
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cost, valid = rng.integers(20, 200, n), rng.choice([0.0, 0.5, 1.0], n)
    places = [({f"f{i % 7}.py"}, {f"f{i % 7}.py::e{i}"}) for i in range(n)]
    p = POLICIES[name]
    S = choose(p, list(rng.permutation(n)), (1 + v[:, 0]) / 2, v @ v.T, valid, cost, 500, places, lam=0.03)
    assert S and len(set(S)) == len(S) and cost[S].sum() <= 500
    assert p.gate is None or (valid[S] >= p.gate).all()


def test_landing_commit_and_leakage_control(tmp_path):
    """A fix is an experience only from the commit where the fixed code is really in history."""
    from scripts.build_coding_bench import build
    r = tmp_path / "r"

    def git(*a):
        return subprocess.run(["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                              check=True, capture_output=True, text=True).stdout.strip()
    r.mkdir()
    git("init", "-q")
    (r / "pkg").mkdir()

    def commit(text):
        (r / "pkg" / "mod.py").write_text(text)
        git("add", "-A")
        git("commit", "-qm", "c", "--allow-empty")
        return git("rev-parse", "HEAD")
    base = commit(OLD)
    unrelated = commit(OLD + "\n\nZ = 1\n")
    new = apply_patch(OLD + "\n\nZ = 1\n", parse_patch(PATCH)[0])[0]
    landed = commit(new)
    changed = commit(new.replace("x + 1", "x + 3"))
    rows = [{"instance_id": i, "created_at": str(k), "base_commit": c, "patch": PATCH if k == 0 else "",
             "problem_statement": i} for k, (i, c) in enumerate(
        [("fix", base), ("early", unrelated), ("after", landed), ("later", changed)])]
    _, out, _ = build("r", rows, str(r))
    by = {x["id"]: x for x in out}
    assert by["fix"]["landed"] == landed
    assert by["early"]["available"] == []                  # created later, but the fix is not merged yet
    assert by["after"]["validity"] == {"fix": 1.0}
    assert by["later"]["validity"] == {"fix": 0.0}


def test_token_cost_covers_joining():
    a, b = "Past issue: x\nFixed in a.py", "Past issue: y\nFixed in b.py"
    assert token_cost(a) + token_cost(b) >= token_cost(a + "\n\n" + b) - 2
