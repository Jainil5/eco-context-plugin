"""The two comparisons a reviewer would ask for: dropping commits at random, and SweRank over the whole codebase."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_random_drop import keep_at_random  # noqa: E402
from build_swerank_full import functions  # noqa: E402


def test_random_drop_removes_exactly_as_many_and_only_known_commits():
    on = np.array([True] * 50 + [False] * 10)
    kept = keep_at_random(on, 40, 1)
    assert kept.sum() == 10 and not kept[50:].any() and (kept == keep_at_random(on, 40, 1)).all()
    assert (kept != keep_at_random(on, 40, 2)).any()


def test_methods_stand_for_their_class_and_plain_classes_stay():
    src = "X = 1\nclass A:\n    def f(self):\n        return 1\nclass B:\n    y = 2\ndef g():\n    pass\n"
    assert set(functions(src)) == {"A.f", "B", "g"}
