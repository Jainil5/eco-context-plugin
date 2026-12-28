"""A small tool-using coding agent (search, open, edit, finish) over a read-only snapshot of a repository.

The agent sees code but never runs it: a run ends in a patch, and the official SWE-bench tests grade the patch later
(scripts/grade_agent.py). Every arm of the experiment uses this same loop; only the memory text differs.
"""
from __future__ import annotations

import difflib
import json
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from systems.coding.state import Repo, file_state, is_test

SYSTEM = """You fix one bug in a Python repository. You can search and open source files and edit them; you cannot run \
code. Find the code responsible, make the smallest correct change, then call finish. Do not edit tests. You have \
{explore} calls for search and open; after that only edit is accepted. Edit as soon as you know the fix."""

MEMORY = """

## Notes from past fixes in this repository
These may or may not be related. The code may have changed since they were written, so check before relying on them.

{memory}"""


def _tool(name: str, description: str, required: list[str], **props) -> dict:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        "required": required}}}


TOOLS = [
    _tool("search", "Search the source files for a regular expression (tests excluded).", ["pattern"],
          pattern=("string", "Python regular expression, matched line by line")),
    _tool("open", "Open a file. Give a symbol or a line to see code; with neither, you get an outline.", ["path"],
          path=("string", "path from the repository root"),
          symbol=("string", "function, class, or Class.method to show in full"),
          line=("integer", "show the code around this line")),
    _tool("edit", "Replace a snippet of a file: one or more whole lines, or a unique part of one line.",
          ["path", "old", "new"], path=("string", "path from the repository root"),
          old=("string", "the current code to replace"), new=("string", "the replacement code"),
          line=("integer", "if `old` occurs more than once: the line of the one to change"),
          all=("boolean", "if `old` occurs more than once: change every one")),
    _tool("finish", "Call this when the fix is complete.", []),
]


_NUM = re.compile(r"^\s*\d+\t")


def _unnumber(text: str) -> str:
    """Drops the line numbers `open` prints, when every non-empty line carries one."""
    ls = text.split("\n")
    if all(_NUM.match(l) or not l.strip() for l in ls):
        return "\n".join(_NUM.sub("", l) for l in ls)
    return text


def all_equal(have: list[str], want: list[str]) -> bool:
    return all(h.strip() == w.strip() for h, w in zip(have, want))


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _reindent(put: list[str], want: list[str], have: list[str]) -> list[str]:
    """Shifts the replacement by however far the snippet's indentation was off from the file's."""
    k = next(i for i, w in enumerate(want) if w.strip())
    shift = _indent(have[k]) - _indent(want[k])
    return [(" " * max(0, _indent(l) + shift) + l.lstrip()) if l.strip() else "" for l in put]


class Workspace:
    """The repository at one commit plus the agent's edits, all in memory."""

    def __init__(self, repo: Repo, commit: str, max_lines: int = 90, max_hits: int = 14):
        self.repo, self.tree = repo, {p: s for p, s in repo.tree(commit).items() if not is_test(p)}
        self.edits: dict[str, str] = {}
        self.opened: list[str] = []
        self.max_lines, self.max_hits = max_lines, max_hits

    def text(self, path: str) -> str:
        return self.edits[path] if path in self.edits else self.repo.show(self.tree[path])

    def _missing(self, path: str) -> str:
        base = path.rsplit("/", 1)[-1]
        near = [p for p in self.tree if p.rsplit("/", 1)[-1] == base][:5]
        return f"No source file {path}." + (f" Similar: {', '.join(near)}" if near else "")

    def search(self, pattern: str) -> str:
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        hits = [(p, n, l.strip()[:140]) for p in self.tree for n, l in enumerate(self.text(p).splitlines(), 1)
                if rx.search(l)]
        if not hits:
            return "No matches."
        out = [f"{p}:{n}: {l}" for p, n, l in hits[:self.max_hits]]
        if len(hits) > self.max_hits:
            top = Counter(p for p, _, _ in hits).most_common(8)
            out = [f"{len(hits)} matches. Files with the most: " + ", ".join(f"{p} ({c})" for p, c in top)] + out
        return "\n".join(out)

    def open(self, path: str, symbol: str = "", line: int = 0) -> str:
        if path not in self.tree:
            return self._missing(path)
        self.opened.append(path)
        src = self.text(path)
        lines, st = src.splitlines(), file_state(src)
        if symbol:
            hit = [n for n in st.entities if n == symbol or n.split(".")[-1] == symbol.split(".")[-1]]
            hit.sort(key=lambda n: (n != symbol, st.entities[n][0]))
            if not hit:
                return f"No symbol {symbol} in {path}. " + self._outline(path, st)
            a, b, _ = st.entities[hit[0]]
        elif line:
            a, b = max(1, int(line) - self.max_lines // 3), len(lines)
        else:
            return self._outline(path, st)
        end = min(b, a + self.max_lines - 1, len(lines))
        more = f"\n... continues to line {b}; open with line={end + 1} for more" if symbol and end < b else ""
        return f"{path}\n" + "\n".join(f"{n}\t{lines[n - 1]}" for n in range(a, end + 1)) + more

    def _outline(self, path: str, st) -> str:
        names = [f"{n} {a}-{b}" for n, (a, b, _) in st.entities.items() if not n.startswith("<module>")]
        extra = f"; and {len(names) - 60} more" if len(names) > 60 else ""
        return f"Outline of {path}: " + ("; ".join(names[:60]) or "no functions or classes") + extra

    def edit(self, path: str, old: str, new: str, line: int = 0, all: bool = False) -> str:
        if path not in self.tree:
            return self._missing(path)
        src = self.text(path)
        lines, want, put = src.split("\n"), _unnumber(old).strip("\n").split("\n"), _unnumber(new).strip("\n").split("\n")
        if not old.strip():
            return "Edit refused: `old` is empty."
        if old.strip() == new.strip():
            return "Edit refused: `old` and `new` are the same."
        starts = []                                    # whole lines first, ignoring indentation
        for i in range(len(lines) - len(want) + 1):
            if all_equal(lines[i:i + len(want)], want) and (not starts or i >= starts[-1] + len(want)):
                starts.append(i)
        if not starts:                                 # then part of a line
            if len(want) > 1 or want[0].strip() not in src:
                return f"Edit refused: `old` is not in {path}. " + self._closest(path, lines, want)
            old1 = want[0].strip()
            starts = [i for i, l in enumerate(lines) if old1 in l]
        else:
            old1 = None
        if len(starts) > 1 and not all:
            if not line:
                return (f"Edit refused: `old` occurs at lines {', '.join(str(i + 1) for i in starts[:12])}. "
                        "Repeat with line=<one of them>, or all=true to change every one.")
            starts = [min(starts, key=lambda i: abs(i + 1 - int(line)))]
        for i in reversed(starts):
            if old1 is not None:
                lines[i] = lines[i].replace(old1, "\n".join(put).strip())
            else:
                lines[i:i + len(want)] = _reindent(put, want, lines[i:i + len(want)])
        out = "\n".join(lines)
        if file_state(src).parsed and not file_state(out).parsed:
            return "Edit refused: the file would no longer be valid Python. Check the indentation and brackets."
        self.edits[path] = out
        return "Edit applied. Call finish if the fix is complete."

    def _closest(self, path: str, lines: list[str], want: list[str], span: int = 16) -> str:
        """The code most like a snippet that was not found, so the next attempt can copy it."""
        want_l = [w.strip() for w in want if w.strip()]
        near = {w: set(difflib.get_close_matches(w, {l.strip() for l in lines if l.strip()}, 3, 0.7)) for w in want_l}
        score = [sum(l.strip() in near[w] for w in want_l) for l in lines]
        if not any(score):
            return "Nothing similar is there."
        n = max(len(want), 1)
        i = max(range(len(lines)), key=lambda i: (sum(score[i:i + n]), -i))
        a, b = max(0, i - 3), min(len(lines), i + max(n, span - 6) + 3)
        return "The closest code is:\n" + "\n".join(f"{k + 1}\t{lines[k]}" for k in range(a, b))

    def patch(self) -> str:
        """The edits as one git diff."""
        out = []
        for path, text in sorted(self.edits.items()):
            old = self.repo.show(self.tree[path])
            if old == text:
                continue
            with tempfile.TemporaryDirectory() as d:
                for side, t in (("a", old), ("b", text)):
                    f = Path(d, side, path)
                    f.parent.mkdir(parents=True)
                    f.write_text(t, newline="")
                r = subprocess.run(["git", "diff", "--no-index", "--no-prefix", "--no-color", f"a/{path}", f"b/{path}"],
                                   cwd=d, capture_output=True, text=True)
            out.append(r.stdout)
        return "".join(out)


class UnreadableCall(Exception):
    """The model wrote a tool call the server could not parse."""


def chat(cfg: dict, messages: list[dict], tools: list[dict], key: str = "none") -> dict:
    """One call to any OpenAI-compatible endpoint."""
    body = {"model": cfg["model"], "messages": messages, "tools": tools, "temperature": 0,
            "max_tokens": cfg["max_tokens"], **(cfg.get("extra_body") or {})}
    req = urllib.request.Request(cfg["base_url"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=cfg.get("timeout", 1800)) as r:
            return json.load(r)
    except urllib.error.HTTPError as err:
        text = err.read().decode(errors="replace")
        if err.code == 500 and "model produced output that does not match" in text:     # llama.cpp's parse failure
            raise UnreadableCall(text[:300]) from err
        raise


def run_agent(ws: Workspace, issue: str, memory: str, explore: int, attempts: int, call) -> dict:
    """Runs the loop: at most `explore` search / open calls, then up to `attempts` more turns to edit and finish.

    `call(messages, tools)` -> an OpenAI chat completion. Returns the patch and what happened."""
    top = ", ".join(sorted({p.split("/")[0] + ("/" if "/" in p else "") for p in ws.tree})[:25])
    user = f"## Issue\n{issue}\n\n## Top level of the repository\n{top}"
    if memory:
        user += MEMORY.format(memory=memory)
    msgs = [{"role": "system", "content": SYSTEM.format(explore=explore)}, {"role": "user", "content": user}]
    log, usage, end, turns = [], Counter(), "turns", explore + attempts
    for t in range(turns):
        try:
            r = call(msgs, TOOLS)
        except UnreadableCall as err:                  # costs the turn, like bad arguments; a retry would repeat it
            log.append({"turn": t, "tool": None, "result": f"Unreadable tool call: {err}"})
            msgs.append({"role": "user", "content": "Your last tool call could not be read. " + (
                "Call finish, or edit again." if ws.edits else
                "Call edit now with your best attempt." if t >= explore - 1 else "Use a tool: search, open or edit.")})
            continue
        usage += Counter({k: v for k, v in (r.get("usage") or {}).items() if isinstance(v, int)})
        m = r["choices"][0]["message"]
        calls = (m.get("tool_calls") or [])[:1]        # one action per turn, so every arm has the same budget
        msgs.append({k: v for k, v in {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls,
                                       "reasoning_content": m.get("reasoning_content")}.items() if v or k == "content"})
        if not calls:
            log.append({"turn": t, "tool": None, "result": (m.get("content") or "")[:300]})
            if ws.edits:
                end = "stopped"
                break
            msgs.append({"role": "user", "content":
                         "Call edit now with your best attempt." if t >= explore - 1 else "Use a tool: search, open or edit."})
            continue
        name, raw = calls[0]["function"]["name"], calls[0]["function"]["arguments"]
        try:
            a = json.loads(raw or "{}")
            if name == "finish":
                if ws.edits:
                    log.append({"turn": t, "tool": name, "args": a, "result": ""})
                    end = "finish"
                    break
                res = "No edit has been made yet. Make the fix with edit first."
            elif name in ("search", "open") and t >= explore:
                res = "Refused: no search or open calls left. " + ("Call finish." if ws.edits else "Call edit now.")
            elif name in ("search", "open", "edit"):
                res = getattr(ws, name)(**{k: v for k, v in a.items() if v is not None})
            else:
                res = f"Unknown tool {name}."
        except (json.JSONDecodeError, TypeError, ValueError) as err:
            a, res = {"raw": raw[:300]}, f"Bad arguments: {err}"
        log.append({"turn": t, "tool": name, "args": a, "result": res[:400]})
        if t == explore - 1 and not ws.edits:
            res += "\n[No search or open calls left. Your next call must be edit.]"
        msgs.append({"role": "tool", "tool_call_id": calls[0].get("id", ""), "content": res})
    return {"patch": ws.patch(), "opened": list(dict.fromkeys(ws.opened)), "edited": sorted(ws.edits), "end": end,
            "turns": len(log), "usage": dict(usage), "log": log}
