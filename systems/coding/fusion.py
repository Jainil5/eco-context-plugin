"""ECO-History: files ranked by reading the code and by asking the project's whole commit history.

Three groups of features for every file, one linear listwise-softmax model on top (systems/coding/rank.py `fit`):
  code     BM25 on files and functions, file embeddings, paths and names in the issue
  reader   SweRankEmbed cosines of the file's best functions
  memory   every earlier commit is a memory. Commits similar to the issue, by words and by meaning, vote for the files
           they changed; files that change together share evidence; habits (how often, how recently)
Nothing is dropped for being outdated. `stale="drop"` builds the same memory after removing every commit whose code has
changed again, with all ranks taken anew.
"""
from __future__ import annotations

import numpy as np

from systems.coding.history import COLS, MAX_FILES
from systems.coding.rank import _reciprocal_rank as rr
from systems.coding.rank import _top as top
from systems.coding.rank import file_features

HABITS = ("freq", "freq_year", "freq_fix", "recent")
VOTES = ("msg_vote", "msg_max", "msg_vote_wide", "diff_vote", "diff_max", "diff_vote_wide", "cochange")


def reader(n: int, fns: list[tuple[int, str, float]], candidates: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """(features, plain best cosine per file); files whose functions were not read get the floor value."""
    best: dict[int, list[float]] = {}
    for f, _, c in fns:
        best.setdefault(f, []).append(c)
    s = np.array([c for *_, c in fns]) if fns else np.zeros(1)
    mu, sd = s.mean(), s.std() + 1e-6
    plain, hi, mean, read = np.zeros(n), np.full(n, -2.0), np.full(n, -2.0), np.zeros(n)
    for f, b in best.items():
        plain[f], hi[f], mean[f] = max(b), (max(b) - mu) / sd, (np.mean(b) - mu) / sd
    read[candidates] = 1
    return np.stack([hi / 3, mean / 3, rr(plain), read], 1), plain


def words(H: np.ndarray) -> np.ndarray:
    """Votes of commits that share words with the issue, and evidence spread over files that change together."""
    X = [H[:, COLS.index(c)].astype(float) for c in VOTES]
    return np.stack([f(x) for x in X for f in (top, rr)], 1)


def habits(H: np.ndarray) -> np.ndarray:
    return np.stack([H[:, COLS.index(c)].astype(float) / (1 if c == "recent" else 5) for c in HABITS], 1)


def meaning(commits: list[tuple[str, float, int]], changed: dict[str, list[str]], files: list[str]) -> np.ndarray:
    """Votes of commits whose message means the same as the issue."""
    at, X = {p: i for i, p in enumerate(files)}, np.zeros((len(files), 3))
    if commits:
        cos = np.array([c[1] for c in commits])
        rank = np.empty(len(cos))
        rank[np.argsort(-cos, kind="stable")] = np.arange(len(cos))
        soft = np.exp((cos - cos.max()) / 0.03)
        soft, z = soft / soft.sum(), (cos - cos.mean()) / (cos.std() + 1e-6)
        for j, (sha, *_) in enumerate(commits):
            paths = changed.get(sha, [])
            if len(paths) > MAX_FILES:
                continue
            for p in paths:
                if p in at:
                    q, i = 1 / np.sqrt(len(paths)), at[p]
                    X[i, 0] += soft[j] * q
                    X[i, 1] += np.exp(-rank[j] / 5) * q
                    X[i, 2] = max(X[i, 2], q * z[j])
    return np.stack([top(X[:, 0]), top(X[:, 1]), X[:, 2] / 2, rr(X[:, 1])], 1)


def groups(t: dict, h: dict, deep: dict, dense: np.ndarray, changed: dict, col: dict[str, int], rand: dict) -> dict[str, np.ndarray]:
    """All feature groups of one task. `t`: row of build_rank_features, `h`: of build_history_features, `rand`: the memory
    after dropping as many commits at random as the stale rule drops."""
    d, X, files = dense.astype(float), t["X"], t["files"]
    read, plain = reader(len(files), deep["fn"], deep["cand"])
    return {"code": file_features(X, col, "none", True, d)[0], "reader": read, "plain": plain,
            "issues": file_features(X, col, "keep", False, d)[0],
            "words": words(h["H"]), "habits": habits(h["H"]), "meaning": meaning(deep["commit"], changed, files),
            "words_drop": words(h["H_drop"]), "habits_drop": habits(h["H_drop"]),
            "meaning_drop": meaning(deep["commit_fresh"], changed, files),
            "words_rand": words(rand["H"]), "habits_rand": habits(rand["H"]), "meaning_rand": meaning(rand["commit"], changed, files)}
