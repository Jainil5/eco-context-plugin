"""The whole commit history of a repository as memory.

Every commit before the issue's commit is one memory: its message, the words of the lines it changed, the files and the
functions it touched. Only ancestors of the issue's commit are ever used, so nothing from the fix or after it can enter.
A file that was renamed since is followed through git's own rename records.
"""
from __future__ import annotations

import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass

import numpy as np

from systems.coding.codesearch import code_terms
from systems.coding.state import is_test

MAX_FILES = 30                 # a commit touching more files says little about any of them
DIFF_CHARS = 6000
FIX = re.compile(r"\b(fix\w*|bug\w*|issue\w*|regress\w*|error\w*|crash\w*|clos(e|es|ed)|resolv\w*)\b", re.I)
_DEF = re.compile(r"(?:async\s+def|def|class)\s+(\w+)")


@dataclass
class History:
    shas: list[str]                                    # oldest first
    pos: dict[str, int]
    time: np.ndarray
    fix: np.ndarray                                    # message reads like a bug fix
    names: list[str]                                   # file paths ever seen
    name_id: dict[str, int]
    pair_c: np.ndarray                                 # one row per (commit, non-test Python file)
    pair_f: np.ndarray
    n_files: np.ndarray                                # files per commit
    renames: dict[str, list[tuple[int, str]]]          # old path -> [(commit, new path)]
    funcs: dict[tuple[int, int], set[str]]             # (commit, file) -> function / class names in its hunks
    msg: "Postings"
    diff: "Postings"


class Postings:
    """BM25 index over all commits; queries are masked to the commits that existed."""

    def __init__(self, docs: list[Counter]):
        raw: dict[str, tuple[list[int], list[int]]] = {}
        self.len = np.array([sum(d.values()) for d in docs], dtype=np.float32)
        for i, d in enumerate(docs):
            for t, n in d.items():
                a = raw.setdefault(t, ([], []))
                a[0].append(i)
                a[1].append(n)
        self.post = {t: (np.array(a, dtype=np.int32), np.array(b, dtype=np.float32)) for t, (a, b) in raw.items()}

    def score(self, query: Counter, on: np.ndarray, k1: float = 1.2, b: float = 0.5) -> np.ndarray:
        n = int(on.sum())
        out = np.zeros(len(self.len), dtype=np.float32)
        if not n:
            return out
        norm = k1 * (1 - b + b * self.len / max(float(self.len[on].mean()), 1.0))
        for t in sorted(query):
            if t in self.post:
                i, f = self.post[t]
                keep = on[i]
                i, f = i[keep], f[keep]
                if len(i):
                    out[i] += math.log(1 + (n - len(i) + 0.5) / (len(i) + 0.5)) * f * (k1 + 1) / (f + norm[i])
        return out


def load(repo: str, heads: list[str]) -> History:
    """`heads`: the commits issues start from; only their ancestors are read."""
    cmd = ["bash", "-c", 'exec git -C "$0" -c core.attributesFile=<(echo "*.py diff=python") log --stdin --reverse '
           '--topo-order --diff-merges=first-parent -M -U0 --no-color --no-ext-diff '
           '--format="%x01%H%x02%ct%x02%B%x03" -- "*.py"', repo]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdin.write("\n".join(sorted(set(heads))).encode())
    p.stdin.close()
    shas, times, fix, msgs, diffs, nf = [], [], [], [], [], []
    names, name_id, pc, pf, renames, funcs = [], {}, [], [], {}, {}
    state = {"files": [], "text": [], "size": 0}

    def file_no(path: str) -> int:
        if path not in name_id:
            name_id[path] = len(names)
            names.append(path)
        return name_id[path]

    def close() -> None:
        if not shas:
            return
        c, files = len(shas) - 1, list(dict.fromkeys(state["files"]))
        nf.append(len(files))
        for f in files:
            pc.append(c)
            pf.append(f)
        diffs.append(code_terms("\n".join(state["text"])) if len(files) <= MAX_FILES else Counter())

    head, cur, old = None, None, None
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace")
        if head is not None:                           # inside a message
            body, end, _ = line.partition("\x03")
            head += body
            if end:
                sha, ct, text = head.split("\x02", 2)
                shas.append(sha)
                times.append(int(ct))
                fix.append(bool(FIX.search(text)))
                msgs.append(code_terms(text[:3000]))
                state = {"files": [], "text": [], "size": 0}
                head, cur = None, None
            continue
        if line[0] == "\x01":
            close()
            head = ""
            body, end, _ = line[1:].partition("\x03")
            head = body
            if end:
                sha, ct, text = head.split("\x02", 2)
                shas.append(sha); times.append(int(ct)); fix.append(bool(FIX.search(text))); msgs.append(code_terms(text))
                state = {"files": [], "text": [], "size": 0}
                head, cur = None, None
        elif line.startswith("diff --git "):
            cur = None
        elif line.startswith("rename from "):
            old = line[12:].rstrip("\n")
        elif line.startswith("rename to "):
            new = line[10:].rstrip("\n")
            renames.setdefault(old, []).append((len(shas) - 1, new))
            if not is_test(new):
                state["files"].append(file_no(new))
        elif line.startswith("+++ ") or line.startswith("--- "):
            path = line[4:].rstrip("\n").rstrip("\t")
            if path[:2] in ("a/", "b/") and path.endswith(".py"):
                cur = file_no(path[2:]) if not is_test(path[2:]) else None
                if cur is not None and line[0] == "+":
                    state["files"].append(cur)
        elif cur is not None and line.startswith("@@"):
            m = _DEF.search(line.split("@@", 2)[-1])
            if m:
                funcs.setdefault((len(shas) - 1, cur), set()).add(m[1])
        elif cur is not None and line[0] in "+-":
            m = _DEF.match(line[1:].lstrip())
            if m:
                funcs.setdefault((len(shas) - 1, cur), set()).add(m[1])
            if state["size"] < DIFF_CHARS:
                state["text"].append(line[1:])
                state["size"] += len(line)
    close()
    p.wait()
    return History(shas, {s: i for i, s in enumerate(shas)}, np.array(times), np.array(fix, dtype=bool), names, name_id,
                   np.array(pc, dtype=np.int64), np.array(pf, dtype=np.int64), np.array(nf), renames, funcs,
                   Postings(msgs), Postings(diffs))


COLS = ["msg_vote", "msg_max", "msg_vote_wide", "diff_vote", "diff_max", "diff_vote_wide", "msg_vote_old", "diff_vote_old",
        "freq", "freq_year", "freq_fix", "recent", "cochange", "bio_msg", "bio_diff"]
CTX = ["msg_top", "diff_top", "msg_peak", "diff_peak", "n_commits"]


def locate(h: History, on: np.ndarray, files: list[str]) -> np.ndarray:
    """Number in `files` of every path ever seen, following renames; -1 when it is gone."""
    at = {p: i for i, p in enumerate(files)}
    where = np.full(len(h.names), -1)
    for n, p in enumerate(h.names):
        q, seen = p, set()
        while q not in at and q in h.renames and q not in seen:
            seen.add(q)
            past = [new for c, new in h.renames[q] if on[c]]
            if not past:
                break
            q = past[-1]
        where[n] = at.get(q, -1)
    return where


def stale(h: History, on: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Per commit: has any function it touched been touched again by a later commit that exists at this point? Changes
    outside functions count per file. The same rule as V < 1, read from history instead of comparing texts."""
    if not hasattr(h, "_touch"):
        ids: dict = {}
        rows = [(int(c), int(f), ids.setdefault(n, len(ids))) for c, f in zip(h.pair_c, h.pair_f)
                for n in (h.funcs.get((int(c), int(f))) or [""])]
        h._touch = np.array(rows, dtype=np.int64).reshape(-1, 3)
    c, f, n = h._touch.T
    gone = c[on[c] & (where[f] < 0)]                   # a file that no longer exists cannot match either
    ok = on[c] & (where[f] >= 0)
    c, key = c[ok], where[f[ok]] * (n.max() + 1 if len(n) else 1) + n[ok]
    uniq, inv = np.unique(key, return_inverse=True)
    newest = np.zeros(len(uniq), dtype=np.int64)
    np.maximum.at(newest, inv, c)
    out = np.zeros(len(h.shas), dtype=bool)
    out[c[newest[inv] > c]] = True
    out[gone] = True
    return out


def features(h: History, on: np.ndarray, issue: str, files: list[str], seeds: np.ndarray, now: int) -> tuple[np.ndarray, dict, np.ndarray, dict]:
    """Per file of the current tree: votes from similar commits, habits, and spread from `seeds` (a weight per file) over
    files that changed together. Also issue-level context, and function votes {(file number, short name): weight}."""
    where = locate(h, on, files)
    ok = on[h.pair_c] & (where[h.pair_f] >= 0) & (h.n_files[h.pair_c] <= MAX_FILES)
    C, F = h.pair_c[ok], where[h.pair_f[ok]]
    raw = h.pair_f[ok]
    N, nc = len(files), len(h.shas)
    X = np.zeros((N, len(COLS)), dtype=np.float32)
    ctx = {"n_commits": math.log1p(int(on.sum()))}
    if not len(C):
        return X, {c: 0.0 for c in CTX} | ctx, X[:, 0], {}
    size = np.bincount(C, minlength=nc)
    q = code_terms(issue)
    later = np.zeros(len(C))                           # later commits to the same file: how outdated this memory is
    order = np.lexsort((C, F))
    fo = F[order]
    ends = np.searchsorted(fo, fo, side="right")
    later[order] = ends - 1 - np.arange(len(fo))
    fn_votes: dict = {}
    has = np.zeros(nc, dtype=bool)
    has[C] = True
    for k, (name, post) in enumerate((("msg", h.msg), ("diff", h.diff))):
        s = post.score(q, on & has)
        top = np.argsort(-s, kind="stable")[:200]
        top = top[s[top] > 0]
        ctx[f"{name}_top"] = float(s[top[0]]) / 50 if len(top) else 0.0
        ctx[f"{name}_peak"] = float(s[top[0]] / s[top[:20]].mean()) - 1 if len(top) else 0.0
        for col, tau in ((f"{name}_vote", 5.0), (f"{name}_vote_wide", 40.0)):
            w = np.zeros(nc)
            w[top] = np.exp(-np.arange(len(top)) / tau) / tau
            pw = w[C] / np.sqrt(size[C])
            X[:, COLS.index(col)] = np.bincount(F, pw, N)
            if tau == 5.0:
                X[:, COLS.index(f"{name}_vote_old")] = np.bincount(F, pw * (later > 0), N)
            else:
                for j in np.flatnonzero(pw > 0):
                    for fn in h.funcs.get((int(C[j]), int(raw[j])), ()):
                        fn_votes[int(F[j]), fn] = fn_votes.get((int(F[j]), fn), 0.0) + float(pw[j])
        np.maximum.at(X[:, COLS.index(f"{name}_max")], F, (s[C] / max(s.max(), 1e-9) / np.sqrt(size[C])).astype(np.float32))
    X[:, COLS.index("bio_msg")], X[:, COLS.index("bio_diff")] = (_biography(p, q, on & has, C, F, size, N) for p in (h.msg, h.diff))
    age = (now - h.time[C]) / (365 * 86400)
    X[:, COLS.index("freq")] = np.log1p(np.bincount(F, minlength=N))
    X[:, COLS.index("freq_year")] = np.log1p(np.bincount(F, age < 1, N))
    X[:, COLS.index("freq_fix")] = np.log1p(np.bincount(F, h.fix[C] & (age < 3), N))
    newest = np.full(N, 50.0)
    np.minimum.at(newest, F, np.maximum(age, 0))
    X[:, COLS.index("recent")] = np.exp(-newest * 4)
    deg = np.bincount(F, 1 / size[C], N)               # issue -> file -> commit -> file, never back to the start
    cw = np.bincount(C, (seeds / np.maximum(deg, 1))[F], nc)
    own = np.bincount(F, (seeds / np.maximum(deg, 1))[F] / size[C], N)
    X[:, COLS.index("cochange")] = np.bincount(F, cw[C] / size[C], N) - own
    return X, ctx, np.bincount(F, minlength=N), fn_votes


def _biography(post: Postings, query: Counter, on: np.ndarray, C: np.ndarray, F: np.ndarray, size: np.ndarray, N: int) -> np.ndarray:
    """BM25 where a file's document is everything its past commits said: a term counts once per commit, shared among the
    files of that commit. Issues are written in the language of commit messages more than in that of code."""
    share = 1 / np.sqrt(size[C])
    length = np.bincount(F, share, N)
    alive = length > 0
    n, mean = int(alive.sum()), length[alive].mean()
    norm = 1.2 * (0.25 + 0.75 * length / mean)
    out = np.zeros(N)
    for t in sorted(query):
        if t not in post.post:
            continue
        i, _ = post.post[t]
        has = np.zeros(len(on), dtype=bool)
        has[i] = True
        has &= on
        tf = np.bincount(F, share * has[C], N)
        df = int((tf > 0).sum())
        if df:
            out += math.log(1 + (n - df + 0.5) / (df + 0.5)) * tf * 2.2 / (tf + norm)
    return out
