import json
import subprocess
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from systems.coding.agent import UnreadableCall, Workspace, chat, run_agent
from systems.coding.state import Repo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from grade_agent import mcnemar, metrics, patch_key  # noqa: E402

SRC = "import os\n\n\ndef area(w, h):\n    return w + h\n\n\nclass Box:\n    def size(self):\n        return 1\n"


@pytest.fixture
def ws(tmp_path):
    for p, t in {"pkg/shape.py": SRC, "tests/test_shape.py": "def area(): pass\n"}.items():
        (tmp_path / p).parent.mkdir(exist_ok=True)
        (tmp_path / p).write_text(t)
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *cmd], cwd=tmp_path, check=True)
    return Workspace(Repo(tmp_path / ".git"), "HEAD")


def script(*calls):
    it = iter(calls)

    def call(msgs, tools):
        name, a = next(it)
        return {"usage": {"prompt_tokens": 5}, "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "1", "function": {"name": name, "arguments": a if isinstance(a, str) else json.dumps(a)}}]}}]}
    return call


FIX = ("edit", {"path": "pkg/shape.py", "old": "w + h", "new": "w * h"})


def test_search_skips_tests_and_survives_a_bad_regex(ws):
    assert ws.search("def area") == "pkg/shape.py:4: def area(w, h):"
    assert "pkg/shape.py:4" in ws.search("area(")


def test_open_symbol_outline_and_missing_path(ws):
    assert "4\tdef area(w, h):" in ws.open("pkg/shape.py", symbol="area")
    assert "Box.size 9-10" in ws.open("pkg/shape.py")
    assert "Similar: pkg/shape.py" in ws.open("old/shape.py")


def test_edit_refuses_ambiguous_missing_and_broken_code(ws):
    assert "occurs at lines 5, 10" in ws.edit("pkg/shape.py", "return", "yield")
    assert "Nothing similar" in ws.edit("pkg/shape.py", "nope", "x")
    r = ws.edit("pkg/shape.py", "def area(w, h):\n    return w - h", "x")
    assert "not in pkg/shape.py" in r and "5\t    return w + h" in r      # shows the real code to copy
    assert "valid Python" in ws.edit("pkg/shape.py", "    return w + h", "return (")
    assert ws.patch() == ""


def test_patch_applies_with_git(ws, tmp_path):
    ws.edit("pkg/shape.py", "w + h", "w * h")
    subprocess.run(["git", "apply", "-"], input=ws.patch(), text=True, cwd=tmp_path, check=True)
    assert "return w * h" in (tmp_path / "pkg/shape.py").read_text()


def test_exploration_budget_is_enforced_then_edit_still_works(ws):
    r = run_agent(ws, "bug", "", 1, 4, script(("search", {"pattern": "area"}), ("open", {"path": "pkg/shape.py"}), FIX,
                                              ("finish", {})))
    assert r["log"][1]["result"].startswith("Refused") and r["opened"] == []
    assert r["end"] == "finish" and r["edited"] == ["pkg/shape.py"] and r["usage"]["prompt_tokens"] == 20


def test_finish_without_edit_and_bad_json_do_not_end_the_run(ws):
    r = run_agent(ws, "bug", "", 0, 3, script(("finish", {}), ("edit", "{bad"), FIX))
    assert r["patch"] and r["end"] == "turns"


def test_memory_is_the_only_difference_between_arms(ws):
    seen = []

    def call(msgs, tools):
        seen.append(msgs[1]["content"])
        return {"choices": [{"message": {"content": "?"}}]}
    run_agent(ws, "bug", "", 1, 0, call)
    run_agent(ws, "bug", "past fix", 1, 0, call)
    assert seen[1].startswith(seen[0]) and "past fix" in seen[1] and "Notes" not in seen[0]


def test_grading_helpers():
    assert mcnemar(0, 0) == 1.0 and mcnemar(6, 0) == pytest.approx(0.03125)
    r = {"task": "t", "patch": "", "gold_files": ["a"], "edited": [], "opened": ["a"], "memory_files": [], "turns": 1,
         "usage": {}}
    assert metrics(r, {})["resolved"] is False                        # empty patch: unresolved, not "no verdict"
    r["patch"] = "x"
    assert metrics(r, {})["resolved"] is None and metrics(r, {patch_key(r): True})["resolved"] is True


@pytest.mark.parametrize("old,new", [
    ("return w + h", "return w * h"),                                    # part of a line
    ("5\t    return w + h", "5\t    return w * h"),                      # copied with its line number
    ("def area(w, h):\n  return w + h", "def area(w, h):\n    return w * h"),
    ("    def area(w, h):\n        return w + h\n", "    def area(w, h):\n        return w * h\n"),   # shifted indent
])
def test_edit_accepts_harmless_differences(ws, old, new):
    assert ws.edit("pkg/shape.py", old, new).startswith("Edit applied")
    assert ws.text("pkg/shape.py") == SRC.replace("w + h", "w * h")


def test_edit_one_of_several_or_all(ws):
    assert ws.edit("pkg/shape.py", "return", "yield", line=10).startswith("Edit applied")
    assert ws.text("pkg/shape.py").count("yield") == 1 and "yield 1" in ws.text("pkg/shape.py")
    assert ws.edit("pkg/shape.py", "w", "v", all=True).startswith("Edit applied")
    assert "def area(v, h):\n    return v + h" in ws.text("pkg/shape.py")


@pytest.mark.parametrize("message, error", [
    ("The model produced output that does not match the expected peg-native format", UnreadableCall),
    ("out of memory", urllib.error.HTTPError)])
def test_only_a_parse_failure_is_an_unreadable_call(message, error):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(500)
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"code": 500, "message": message}}).encode())

        def log_message(self, *a):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with pytest.raises(error):
            chat({"model": "m", "max_tokens": 5, "base_url": f"http://127.0.0.1:{srv.server_port}/v1"}, [], [])
        srv.shutdown()


def test_an_unreadable_call_costs_one_turn(ws):
    rest, n = script(FIX), iter(range(9))

    def call(msgs, tools):
        if next(n) == 0:
            raise UnreadableCall("x")
        return rest(msgs, tools)
    r = run_agent(ws, "bug", "", 0, 2, call)
    assert r["turns"] == 2 and "Unreadable" in r["log"][0]["result"] and "w * h" in r["patch"]
