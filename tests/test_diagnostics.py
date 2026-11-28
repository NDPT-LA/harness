import sys
from pathlib import Path

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.diagnostics import Diagnostics, builtin_check
from harness.hooks import HookManager
from harness.tools.builtin import Workspace, default_registry

FAKE_LSP = [sys.executable, str(Path(__file__).parent / "fixtures" / "fake_lsp.py")]


def test_builtin_syntax_checks(tmp_path):
    assert "python syntax" in builtin_check(Path("a.py"), "def f(:\n")[0]
    assert "json syntax" in builtin_check(Path("a.json"), "{bad}")[0]
    assert builtin_check(Path("a.py"), "x = 1\n") == [] and builtin_check(Path("a.md"), "{bad") == []


def test_lsp_errors_come_back_with_the_edit_result(tmp_path):
    (tmp_path / "a.py").write_text("def get_user(u):\n    return u\n")
    diag = Diagnostics(tmp_path, {"fake": {"command": FAKE_LSP, "extensions": [".py"]}})
    hooks = HookManager()
    diag.install(hooks)
    client = FakeClient(
        resp("tool_use", tool_use("t1", "edit_file", {"path": "a.py", "old_string": "return u", "new_string": "return usr"})),
        resp("tool_use", tool_use("t2", "edit_file", {"path": "a.py", "old_string": "return usr", "new_string": "return u"})),
        resp("end_turn", text("fixed")),
    )
    try:
        Agent(claude(client), default_registry(Workspace(tmp_path)), hooks=hooks).run("edit")
        first = client.requests[1]["messages"][-1]["content"][0]["content"]
        assert "[diagnostics]" in first and 'a.py:2:12: error: "usr" is not defined (fakecheck)' in first
        second = client.requests[2]["messages"][-1]["content"][0]["content"]
        assert "[diagnostics]" not in second  # didChange: the server cleared it
    finally:
        diag.close()


def test_syntax_error_reported_without_a_server(tmp_path):
    hooks = HookManager()
    Diagnostics(tmp_path).install(hooks)
    client = FakeClient(resp("tool_use", tool_use("t1", "write_file", {"path": "b.py", "content": "def f(:\n"})),
                        resp("end_turn", text("ok")))
    Agent(claude(client), default_registry(Workspace(tmp_path)), hooks=hooks).run("write")
    assert "b.py:1:7: error:" in client.requests[1]["messages"][-1]["content"][0]["content"]


def test_patch_paths_are_checked(tmp_path):
    (tmp_path / "c.json").write_text("{}\n")
    d = Diagnostics(tmp_path)
    from harness.hooks import HookEvent

    res = d.hook(HookEvent("PostToolUse", tool_name="apply_patch", tool_input={},
                           tool_result="Patched: c.json", is_error=False))
    assert res is None
    (tmp_path / "c.json").write_text("{oops\n")
    res = d.hook(HookEvent("PostToolUse", tool_name="apply_patch", tool_input={},
                           tool_result="Patched: c.json", is_error=False))
    assert "c.json:1:2: error" in res.context
