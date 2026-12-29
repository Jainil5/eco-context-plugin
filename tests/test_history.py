"""Commit history as memory: ancestors only, renames, staleness, biographies."""
import subprocess

import numpy as np
import pytest

from systems.coding.history import COLS, features, load, locate, stale


@pytest.fixture()
def repo(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                              check=True, capture_output=True, text=True).stdout.strip()

    def commit(msg, **files):
        for name, text in files.items():
            (tmp_path / f"{name}.py").write_text(text)
        git("add", "-A")
        git("commit", "-qm", msg)
        return git("rev-parse", "HEAD")
    git("init", "-q")
    body = "def parse(x):\n    return x\n\n\ndef other(y):\n    return y\n" + "# filler\n" * 20
    shas = [commit("add parser", reader=body, plot="def draw():\n    return 1\n"),
            commit("fix unicode crash in parser", reader=body.replace("return x", "return str(x)")),
            commit("draw nicer lines", plot="def draw():\n    return 2\n")]
    git("mv", "reader.py", "loader.py")
    shas.append(commit("rename reader"))
    shas.append(commit("the future: unicode everywhere", plot="def draw():\n    return 3\n"))
    return str(tmp_path), shas


def setup(repo, base):
    path, shas = repo
    h = load(path, [shas[-1]])
    on = np.zeros(len(h.shas), dtype=bool)
    on[[h.pos[s] for s in shas[:base + 1]]] = True
    return h, on


def test_votes_follow_a_rename(repo):
    h, on = setup(repo, 3)
    X, ctx, _, fns = features(h, on, "unicode crash when parsing", ["loader.py", "plot.py"], np.array([1.0, 0.0]), 2 ** 31)
    for c in ("msg_vote", "bio_msg"):
        assert X[0, COLS.index(c)] > X[1, COLS.index(c)]
    assert any(f == 0 and name == "parse" for f, name in fns)


def test_later_commits_are_invisible(repo):
    h, on = setup(repo, 3)
    X = features(h, on, "future everywhere", ["loader.py", "plot.py"], np.zeros(2), 2 ** 31)[0]
    assert not X[:, [COLS.index(c) for c in ("msg_vote", "msg_max", "bio_msg")]].any()
    on[:] = True
    assert features(h, on, "future everywhere", ["loader.py", "plot.py"], np.zeros(2), 2 ** 31)[0][1, 0] > 0


def test_stale_when_a_touched_function_changed_again_or_its_file_is_gone(repo):
    h, on = setup(repo, 2)
    old = stale(h, on, locate(h, on, ["reader.py", "plot.py"]))
    _, shas = repo
    assert [bool(old[h.pos[s]]) for s in shas[:3]] == [True, False, False]
    assert not old[~on].any()
    assert stale(h, on, locate(h, on, ["plot.py"]))[h.pos[shas[1]]]
