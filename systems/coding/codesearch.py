"""Search over the current code, the baseline a coding memory has to add something to.

BM25 at two levels (whole files, and single functions / classes) over the non-test Python files of one commit, plus
direct mentions of a path, module or name in the issue. Indexes are per blob, so moving to the next commit only costs
the files that changed.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from systems.coding.state import file_state, is_test

_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
STOP = frozenset("the a an is are was were be been to of in on for and or not it this that with as at by from if else "
                 "def class self return import none true false we you can but when have has do does i my there no so".split())
K1, B = 1.2, 0.75


def code_terms(text: str) -> Counter:
    """Identifiers, whole and split at case changes and underscores, lower-cased."""
    out: Counter = Counter()
    for w in _ID.findall(text):
        low = w.lower()
        parts = [p.lower() for p in _PART.findall(w)]
        for t in {low, *parts} if len(parts) > 1 else {low}:
            if len(t) > 1 and t not in STOP:
                out[t] += 1
    return out


@dataclass
class BlobIndex:
    terms: Counter
    length: int
    names: list[str]                                   # functions, methods, classes
    name_len: list[int]
    postings: dict[str, list[tuple[int, int]]]         # term -> [(entity number, count)]


def index_blob(text: str, path: str) -> BlobIndex:
    words = " ".join(path[:-3].split("/"))
    terms = code_terms(text + "\n" + words)
    names, lens, postings = [], [], {}
    for name, (_, _, body) in file_state(text).entities.items():
        if name.startswith("<module>"):
            continue
        c = code_terms(body + "\n" + name)
        for t, n in c.items():
            postings.setdefault(t, []).append((len(names), n))
        names.append(name)
        lens.append(sum(c.values()))
    return BlobIndex(terms, sum(terms.values()), names, lens, postings)


def follow(path: str, names: list[str], files: dict[str, BlobIndex]) -> str | None:
    """Where a file that is gone went. `names` are the functions and classes the memory touched in it.

    Same file name up to case and outer underscores (logistic.py -> _logistic.py), or a package made out of it
    (impute.py -> impute/_base.py): needs one of the names, or the same folder. Any other file needs all the names, at
    least two, and must be the only such file. Uses the current tree only, no git history."""
    stem = lambda p: p.rsplit("/", 1)[-1][:-3].strip("_").lower()  # noqa: E731
    folder, want, best = path.rpartition("/")[0], set(names), []
    for p, ix in files.items():
        hit = len(want & set(ix.names))
        if stem(p) == stem(path) or p.startswith(path[:-3] + "/"):
            near = p.rpartition("/")[0] == folder
            if hit or (near and stem(p) == stem(path)):
                best.append((hit, near, -len(p), p))
    if best:
        return max(best)[-1]
    if len(want) >= 2:
        whole = [p for p, ix in files.items() if want <= set(ix.names)]
        if len(whole) == 1:
            return whole[0]
    return None


def _idf(n: int, df: int) -> float:
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def _tf(f: int, length: int, mean: float) -> float:
    return f * (K1 + 1) / (f + K1 * (1 - B + B * length / mean))


class CodeSearch:
    """`at(tree, show)` moves to a commit; `search(issue)` scores its files and functions."""

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], BlobIndex] = {}
        self.files: dict[str, BlobIndex] = {}

    def at(self, tree: dict[str, str], show) -> None:
        now = {}
        for path, sha in tree.items():
            if not is_test(path):
                k = (path, sha)
                now[k] = self.blobs.get(k) or index_blob(show(sha) or "", path)
        self.blobs = now
        self.files = {p: ix for (p, _), ix in now.items()}

    def search(self, issue: str) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        """(file -> BM25, file -> {function: BM25}); query terms count once, longer issues do not dominate."""
        q = sorted(code_terms(issue))
        n = max(len(self.files), 1)
        mean = sum(ix.length for ix in self.files.values()) / n or 1.0
        n_e = max(sum(len(ix.names) for ix in self.files.values()), 1)
        mean_e = sum(sum(ix.name_len) for ix in self.files.values()) / n_e or 1.0
        idf = {t: _idf(n, sum(t in ix.terms for ix in self.files.values())) for t in q}
        idf_e = {t: _idf(n_e, sum(len(ix.postings.get(t, ())) for ix in self.files.values())) for t in q}
        by_file, by_name = {}, {}
        for path, ix in self.files.items():
            hit = [t for t in q if t in ix.terms]
            by_file[path] = sum(idf[t] * _tf(ix.terms[t], ix.length, mean) for t in hit)
            s = [0.0] * len(ix.names)
            for t in hit:
                for i, f in ix.postings.get(t, ()):
                    s[i] += idf_e[t] * _tf(f, ix.name_len[i], mean_e)
            by_name[path] = dict(zip(ix.names, s))
        return by_file, by_name


def mentions(issue: str, files: dict[str, BlobIndex]) -> tuple[dict[str, float], dict[str, set[str]]]:
    """(file -> 1 if the issue spells its path or dotted module, else 0; file -> its functions named in the issue).

    A name counts when the issue has it as an identifier of 4+ characters that is not a plain lower-case word."""
    text = issue.replace("\\", "/")
    ids = {w for w in _ID.findall(issue) if len(w) >= 4 and ("_" in w.strip("_") or w != w.lower())}
    called = {w for w in re.findall(r"([A-Za-z_]\w{2,})\s*\(", issue)} | {w for w in re.findall(r"[.`]([A-Za-z_]\w{2,})", issue)}
    ids |= called
    spelled, named = {}, {}
    for path, ix in files.items():
        tail = "/".join(path.split("/")[-2:])
        mod = path[:-3].removesuffix("/__init__").replace("/", ".").removeprefix("src.").removeprefix("lib.")
        dotted = "." in mod and re.search(rf"(?<![\w.]){re.escape(mod)}(?!\w)", text) is not None
        spelled[path] = float(("/" in tail and tail in text) or dotted)
        named[path] = {n for n in ix.names if n.rsplit(".", 1)[-1] in ids}
    return spelled, named
