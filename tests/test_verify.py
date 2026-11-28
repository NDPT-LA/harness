from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig
from harness.hooks import HookManager, HookResult
from harness.tools.builtin import Workspace, default_registry
from harness.verify import check_gate, from_config

import pytest

BROKEN = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TEST = "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
PYTEST = "python -m pytest -q -p no:cacheprovider"


def agent_with(tmp_path, client, hooks, **cfg):
    return Agent(claude(client), default_registry(Workspace(tmp_path)), AgentConfig(**cfg), hooks=hooks)


def gate_hooks(tmp_path):
    hooks = HookManager(cwd=tmp_path)
    hooks.register("Stop", check_gate(PYTEST, tmp_path), name="verify")
    return hooks


def test_failing_checks_send_the_agent_back_to_work(tmp_path):
    (tmp_path / "test_calc.py").write_text(TEST)
    client = FakeClient(
        resp("tool_use", tool_use("t1", "write_file", {"path": "calc.py", "content": BROKEN})),
        resp("end_turn", text("done")),
        resp("tool_use", tool_use("t2", "write_file", {"path": "calc.py", "content": FIXED})),
        resp("end_turn", text("fixed, tests pass")),
    )
    result = agent_with(tmp_path, client, gate_hooks(tmp_path)).run("write add()")
    assert result.final_text == "fixed, tests pass" and result.stop_reason == "end_turn"
    note = client.requests[2]["messages"][-1]["content"]
    note = note if isinstance(note, str) else note[0]["text"]
    assert "[Stop hook]" in note and "exited 1" in note and "assert" in note
    assert len(client.requests) == 4


def test_gate_gives_up_after_max_blocks(tmp_path):
    (tmp_path / "test_calc.py").write_text(TEST)
    client = FakeClient(
        resp("tool_use", tool_use("t1", "write_file", {"path": "calc.py", "content": BROKEN})),
        resp("end_turn", text("done")),
        resp("end_turn", text("still done")),
    )
    result = agent_with(tmp_path, client, gate_hooks(tmp_path), max_stop_blocks=1).run("write add()")
    assert result.final_text == "still done" and len(client.requests) == 3


def test_gate_skips_tasks_that_changed_nothing(tmp_path):
    (tmp_path / "test_calc.py").write_text(TEST)  # would fail: calc.py is missing
    client = FakeClient(resp("tool_use", tool_use("t1", "read_file", {"path": "test_calc.py"})),
                        resp("end_turn", text("it tests add()")))
    result = agent_with(tmp_path, client, gate_hooks(tmp_path)).run("what does the test check?")
    assert result.final_text == "it tests add()" and len(client.requests) == 2


def test_no_tests_counts_as_pass(tmp_path):
    client = FakeClient(resp("tool_use", tool_use("t1", "write_file", {"path": "NOTES.md", "content": "hi"})),
                        resp("end_turn", text("ok")))
    agent_with(tmp_path, client, gate_hooks(tmp_path)).run("write notes")
    assert len(client.requests) == 2  # pytest exit 5 (no tests) is not a failure


def test_stop_event_carries_files_and_active_flag(tmp_path):
    seen = []

    def hook(ev):
        seen.append((ev.files_changed, ev.stop_hook_active))
        return HookResult(block=True, reason="again") if not ev.stop_hook_active else None

    hooks = HookManager()
    hooks.register("Stop", hook)
    client = FakeClient(resp("tool_use", tool_use("t1", "write_file", {"path": "a.txt", "content": "x"})),
                        resp("end_turn", text("one")), resp("end_turn", text("two")))
    agent_with(tmp_path, client, hooks).run("go")
    assert seen == [(["a.txt"], False), (["a.txt"], True)]


def test_shell_stop_hook_exit_2_blocks(tmp_path):
    hooks = HookManager(cwd=tmp_path)
    hooks.register_command("Stop", "test -f ok || { echo 'create ok first' >&2; exit 2; }")
    client = FakeClient(resp("end_turn", text("done")),
                        resp("tool_use", tool_use("t1", "write_file", {"path": "ok", "content": ""})),
                        resp("end_turn", text("done now")))
    result = agent_with(tmp_path, client, hooks).run("go")
    assert result.final_text == "done now"
    assert "create ok first" in str(client.requests[1]["messages"][-1]["content"])


def test_config_validation(tmp_path):
    assert from_config({}, tmp_path) is None
    with pytest.raises(ValueError):
        from_config({"cmd": "pytest"}, tmp_path)
