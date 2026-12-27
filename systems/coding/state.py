"""Code state for the chronological replay: patches, code entities, and whether an experience still matches the repo.

An experience is written from a merged fix. It refers to the code entities (functions, methods, classes, or
module-level statements) the fix touched, with their text right after the fix. Later, at another commit, an entity is
unchanged when the same text is still there; `validity` is the unchanged share, V(e, s) of the paper's Section VIII.
"""
from __future__ import annotations

import ast
import re
import subprocess
import textwrap
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FilePatch:
    path: str
    hunks: list[tuple[int, list[str]]] = field(default_factory=list)   # (first old line, raw +/-/space lines)

    def new_side(self) -> list[str]:
        return [l[1:] for _, ls in self.hunks for l in ls if l[:1] in ("+", " ")]

    def added(self) -> list[str]:
        return [l[1:] for _, ls in self.hunks for l in ls if l[:1] == "+"]


def parse_patch(patch: str) -> list[FilePatch]:
    """Python source files changed by a unified diff; tests, new files without hunks and other languages dropped."""
    out: list[FilePatch] = []
    cur, left_old, left_new = None, 0, 0
    for line in patch.splitlines():
        if left_old > 0 or left_new > 0:
            if line.startswith("\\"):
                continue
            cur.hunks[-1][1].append(line or " ")
            left_old -= line[:1] in (" ", "-", "")
            left_new -= line[:1] in (" ", "+", "")
        elif line.startswith("+++ "):
            cur = FilePatch(line[6:].strip() if line[4:6] == "b/" else "")
            out.append(cur)
        elif (m := _HUNK.match(line)) and cur is not None:
            left_old, left_new = int(m[2] or 1), int(m[4] or 1)
            cur.hunks.append((int(m[1]), []))
    return [f for f in out if f.path.endswith(".py") and f.hunks and not is_test(f.path)]


def is_test(path: str) -> bool:
    return any(p in ("tests", "test", "testing") for p in path.split("/")[:-1]) or path.split("/")[-1].startswith("test_")


def apply_patch(old: str, fp: FilePatch) -> tuple[str, set[int]] | None:
    """The file after the patch, and the new line numbers (1-based) it touched; None if the patch does not apply."""
    src, out, touched, at = old.splitlines(), [], set(), 0
    for start, lines in fp.hunks:
        start = max(start - 1, 0)
        out += src[at:start]
        at = start
        for l in lines:
            if l[:1] == "+":
                out.append(l[1:])
                touched.add(len(out))
            else:
                if at >= len(src) or src[at].rstrip() != l[1:].rstrip():
                    return None
                at += 1
                if l[:1] == " ":
                    out.append(src[at - 1])
                else:
                    touched.add(len(out) + 1)          # a deletion touches whatever now sits in its place
    return "\n".join(out + src[at:]) + "\n", touched


def _norm(lines: list[str]) -> str:
    return textwrap.dedent("\n".join(l.rstrip() for l in lines)).strip()


@dataclass
class FileState:
    """One version of a file: its named entities, and its lines for text lookups."""
    entities: dict[str, tuple[int, int, str]]          # qualified name -> (first line, last line, normalized text)
    lines: frozenset[str]
    parsed: bool

    def touched_entities(self, touched: set[int]) -> dict[str, str]:
        """Innermost entity around each touched line -> its text."""
        out = {}
        for n in touched:
            best = min(((b - a, name) for name, (a, b, _) in self.entities.items() if a <= n <= b), default=None)
            if best:
                out[best[1]] = self.entities[best[1]][2]
        return out


@lru_cache(maxsize=6000)
def file_state(text: str) -> FileState:
    lines = text.splitlines()
    stripped = frozenset(l.strip() for l in lines if l.strip())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return FileState({}, stripped, False)
    ents: dict[str, tuple[int, int, str]] = {}

    def add(name: str, node) -> None:
        a = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        ents[name] = (a, node.end_lineno, _norm(lines[a - 1:node.end_lineno]))

    def walk(body, prefix: str) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                add(prefix + node.name, node)
                if isinstance(node, ast.ClassDef):
                    walk(node.body, f"{prefix}{node.name}.")
            elif not prefix:                            # module-level statement: identified by its own text
                key = _norm(lines[node.lineno - 1:node.end_lineno])
                add("<module> " + key.split("\n")[0][:60], node)
    walk(tree.body, "")
    return FileState(ents, stripped, True)


def validity(entities: dict[tuple[str, str], str], state_of) -> float:
    """Share of an experience's entities whose text is unchanged. `state_of(path)` -> FileState | None (deleted)."""
    if not entities:
        return 1.0
    same = 0
    for (path, name), text in entities.items():
        st = state_of(path)
        same += bool(st and name in st.entities and st.entities[name][2] == text)
    return same / len(entities)


class Repo:
    """Read-only access to a bare clone."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._cat = subprocess.Popen(["git", "-C", self.path, "cat-file", "--batch"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._blob: dict[str, str] = {}

    def git(self, *args: str) -> str | None:
        p = subprocess.run(["git", "-C", self.path, *args], capture_output=True, text=True, errors="replace")
        return p.stdout if p.returncode == 0 else None

    def show(self, spec: str) -> str | None:
        """Contents of a blob, by sha or `commit:path`; None if missing."""
        if spec in self._blob:
            return self._blob[spec]
        self._cat.stdin.write((spec + "\n").encode())
        self._cat.stdin.flush()
        head = self._cat.stdout.readline().split()
        if len(head) < 3 or head[-1] == b"missing":
            return None
        data = self._cat.stdout.read(int(head[2]) + 1)[:-1].decode("utf-8", "replace")
        if ":" not in spec:
            self._blob[spec] = data
        return data

    def tree(self, commit: str) -> dict[str, str]:
        """path -> blob sha for every Python file at a commit."""
        out = {}
        for row in (self.git("ls-tree", "-r", "-z", commit) or "").split("\0"):
            meta, _, path = row.partition("\t")
            if path.endswith(".py"):
                out[path] = meta.split()[2]
        return out

    def ancestors(self, commit: str) -> set[str]:
        return set((self.git("rev-list", commit) or "").split())

    def close(self) -> None:
        self._cat.stdin.close()
        self._cat.wait()
