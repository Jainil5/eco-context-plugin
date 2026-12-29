"""ECO-History features: votes from similar commits, and what a ranker without stale commits sees."""
import numpy as np

from systems.coding.fusion import meaning, reader

FILES = ["a.py", "b.py", "c.py"]


def test_the_closest_commit_votes_for_its_files():
    X = meaning([("s1", 0.9, 1), ("s2", 0.5, 0)], {"s1": ["b.py"], "s2": ["a.py", "gone.py"]}, FILES)
    assert X[1].argmax() is not None and (X[1] > X[0]).all() and not X[2].any()


def test_huge_commits_and_no_commits_say_nothing():
    assert not meaning([("s", 0.9, 0)], {"s": ["a.py"] + [f"x{i}.py" for i in range(40)]}, FILES).any()
    assert not meaning([], {}, FILES).any()


def test_reader_ranks_by_best_function_and_floors_unread_files():
    X, plain = reader(3, [(0, "f", 0.2), (0, "g", 0.3), (1, "h", 0.6)], [0, 1])
    assert plain.tolist() == [0.3, 0.6, 0.0]
    assert X[1, 0] > X[0, 0] > X[2, 0] and X[:, 3].tolist() == [1, 1, 0]
