"""Learned ranking of files and functions from code-search and memory features: a listwise softmax over candidates.

One linear score per candidate; the loss is -log of the probability mass on the locations a real fix changed. Small on
purpose: the weights can be read, and the only thing that differs between memory treatments is which columns they see.
"""
from __future__ import annotations

import numpy as np

MEMORY_KINDS = ("none", "keep", "drop", "repair", "trust", "popular", "similar")


def file_features(X: np.ndarray, col: dict[str, int], memory: str, code: bool = True,
                  dense: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """Model inputs for one task. `memory` picks the treatment of memories whose code has changed:

      keep    their votes count like any other, at the path that was stored
      drop    only memories whose code is unchanged vote
      repair  keep, and a moved file's memories follow it to its new path
      trust   repair, with separate learned weights for intact, partly changed and fully changed memories
      popular control: only how often and how recently a file was fixed, nothing about which issue it was
      similar control: the opposite, only votes from similar issues
    """
    g = {c: X[:, i].astype(np.float64) for c, i in col.items()}
    out: dict[str, np.ndarray] = {}
    if code:
        for c in ("bm25_file", "bm25_best_fn"):
            m = g[c].max() if len(g[c]) else 0
            out[c] = g[c] / m if m > 0 else g[c]
            out[c + "_rr"] = _reciprocal_rank(g[c])
        out["path_spelled"], out["names_named"], out["size"] = g["path_spelled"], np.log1p(g["names_named"]), g["size"] / 10
        if dense is not None:                          # semantic search: cosine above the repository's mean
            out["dense"], out["dense_rr"] = (dense - dense.mean()) * 5, _reciprocal_rank(dense - dense.min() + 1e-6)
    if memory == "drop":
        out |= {"vote": g["drop_vote"], "simi": _top(g["simi_intact"]), "fixes": np.log1p(g["fixes_intact"]),
                "recent": g["drop_recent"]}
    elif memory in ("keep", "repair", "popular", "similar"):
        votes = g["vote_intact"] + g["vote_part"] + g["vote_gone"]
        if memory != "keep":
            votes = votes + g["moved_part"] + g["moved_gone"]
        out |= {"vote": votes, "simi": _top(g["simi_intact"] + g["simi_stale"]),
                "fixes": np.log1p(g["fixes_intact"] + g["fixes_stale"]),
                "recent": np.maximum(g["recent_intact"], g["recent_stale"])}
        for c in {"popular": ("vote", "simi"), "similar": ("fixes", "recent")}.get(memory, ()):
            del out[c]
    elif memory == "trust":
        both = g["simi_intact"] + g["simi_stale"]
        m = both.max() if len(both) and both.max() > 0 else 1.0
        out |= {"vote_intact": g["vote_intact"], "vote_part": g["vote_part"] + g["moved_part"],
                "vote_gone": g["vote_gone"] + g["moved_gone"],
                "simi_intact": g["simi_intact"] / m, "simi_stale": g["simi_stale"] / m,
                "fixes_intact": np.log1p(g["fixes_intact"]), "fixes_stale": np.log1p(g["fixes_stale"]),
                "recent_intact": g["recent_intact"], "recent_stale": g["recent_stale"]}
    return np.stack(list(out.values()), 1), list(out)


def fn_features(F: np.ndarray, col: dict[str, int], file_score: np.ndarray, memory: str) -> tuple[np.ndarray, list[str]]:
    """Same for functions; `file_score` is the file ranker's log-probability of each function's file."""
    g = {c: F[:, i].astype(np.float64) for c, i in col.items()}
    m = g["bm25_fn"].max() if len(F) else 0
    out = {"bm25_fn": g["bm25_fn"] / m if m > 0 else g["bm25_fn"], "bm25_fn_rr": _reciprocal_rank(g["bm25_fn"]),
           "named": g["named"], "is_class": g["is_class"], "size": g["size"] / 10, "file": file_score}
    if memory == "drop":
        out["vote"] = g["drop_vote"]
    elif memory in ("keep", "repair", "similar"):
        out["vote"] = g["vote_intact"] + g["vote_part"] + g["vote_gone"] + (0 if memory == "keep" else g["moved_vote"])
    elif memory == "trust":
        out |= {"vote_intact": g["vote_intact"], "vote_part": g["vote_part"], "vote_gone": g["vote_gone"] + g["moved_vote"]}
    return np.stack(list(out.values()), 1), list(out)


def _reciprocal_rank(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(-x, kind="stable")] = np.arange(len(x))
    return np.where(x > 0, 1 / (1 + r), 0.0)


def _top(x: np.ndarray) -> np.ndarray:
    return x / x.max() if len(x) and x.max() > 0 else x


def log_softmax(s: np.ndarray) -> np.ndarray:
    s = s - s.max()
    return s - np.log(np.exp(s).sum())


def fit(groups: list[tuple[np.ndarray, np.ndarray, float]], l2: float = 1e-3, steps: int = 200, lr: float = 0.1) -> np.ndarray:
    """groups: (features, bool gold mask, weight) per task. Full-batch Adam; deterministic."""
    groups = [g for g in groups if g[1].any()]
    total = sum(w for *_, w in groups)
    sizes = [len(y) for _, y, _ in groups]
    X, y = np.concatenate([g[0] for g in groups]), np.concatenate([g[1] for g in groups]).astype(float)
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    gid, gw = np.repeat(np.arange(len(sizes)), sizes), np.array([w for *_, w in groups]) / total
    sd = X.std(0)
    sd[sd == 0] = 1.0
    X = X / sd
    w, m, v = np.zeros(X.shape[1]), np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for t in range(1, steps + 1):
        s = X @ w
        e = np.exp(s - np.maximum.reduceat(s, start)[gid])
        p = e / np.add.reduceat(e, start)[gid]
        q = e * y / np.add.reduceat(e * y, start)[gid]
        g = X.T @ ((p - q) * gw[gid]) + 2 * l2 * w
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return w / sd
