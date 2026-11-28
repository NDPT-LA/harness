import shlex
import sys

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.checkpoints import MUTATING_TOOLS, Checkpointer
from harness.hooks import HookManager, HookResult
from harness.tools.builtin import Workspace, default_registry


def agent_with(tmp_path, client, hooks):
    return Agent(claude(client), default_registry(Workspace(tmp_path)), hooks=hooks)


def test_pre_tool_use_can_block(tmp_path):
    hooks = HookManager()
    hooks.register("PreToolUse", lambda ev: HookResult(block=True, reason="no writes on Fridays"),
                   matcher="write_file")
    client = FakeClient(resp("tool_use", tool_use("t1", "write_file", {"path": "a", "content": "x"})),
                        resp("end_turn", text("ok")))
    agent_with(tmp_path, client, hooks).run("write")
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] and "no writes on Fridays" in result["content"]
    assert not (tmp_path / "a").exists()


def test_matcher_limits_hooks(tmp_path):
    seen = []
    hooks = HookManager()
    hooks.register("PreToolUse", lambda ev: seen.append(ev.tool_name), matcher="edit_file|write_file")
    client = FakeClient(resp("tool_use", tool_use("t1", "list_dir", {})), resp("end_turn", text("ok")))
    agent_with(tmp_path, client, hooks).run("ls")
    assert seen == []


def test_post_tool_use_adds_context(tmp_path):
    hooks = HookManager()
    hooks.register("PostToolUse", lambda ev: HookResult(context=f"lint: 0 issues in {ev.tool_input['path']}"))
    client = FakeClient(resp("tool_use", tool_use("t1", "write_file", {"path": "a.py", "content": "x=1"})),
                        resp("end_turn", text("ok")))
    agent_with(tmp_path, client, hooks).run("write")
    assert "lint: 0 issues in a.py" in client.requests[1]["messages"][-1]["content"][0]["content"]


def test_user_prompt_submit_blocks_and_adds_context(tmp_path):
    hooks = HookManager()
    hooks.register("UserPromptSubmit", lambda ev: HookResult(block="deploy" in ev.prompt, reason="no deploys"))
    hooks.register("UserPromptSubmit", lambda ev: HookResult(context="Today is release day."))
    client = FakeClient(resp("end_turn", text("ok")))
    agent = agent_with(tmp_path, client, hooks)
    assert agent.run("deploy it").stop_reason == "blocked_by_hook" and client.requests == []
    agent.run("hello")
    assert client.requests[0]["messages"][0]["content"].endswith("Today is release day.")


def test_shell_hook_protocol(tmp_path):
    script = tmp_path / "hook.py"
    script.write_text(
        "import json, sys\n"
        "ev = json.load(sys.stdin)\n"
        "if 'rm ' in ev['tool_input']['command']:\n"
        "    print('rm is not allowed here', file=sys.stderr); sys.exit(2)\n"
        "print('checked: ' + ev['tool_input']['command'])\n")
    cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"  # paths may contain spaces
    hooks = HookManager.from_config(
        {"PreToolUse": [{"matcher": "run_shell", "command": cmd}],
         "PostToolUse": [{"matcher": "run_shell", "command": cmd}]}, cwd=tmp_path)
    client = FakeClient(
        resp("tool_use", tool_use("t1", "run_shell", {"command": "rm -f x"}),
             tool_use("t2", "run_shell", {"command": "echo hi"})),
        resp("end_turn", text("ok")))
    agent_with(tmp_path, client, hooks).run("go")
    r1, r2 = client.requests[1]["messages"][-1]["content"]
    assert r1["is_error"] and "rm is not allowed here" in r1["content"]
    assert "hi" in r2["content"] and "checked: echo hi" in r2["content"]


def test_broken_hook_does_not_kill_the_agent(tmp_path):
    warnings = []
    hooks = HookManager(on_warning=warnings.append)
    hooks.register("PreToolUse", lambda ev: 1 / 0)
    client = FakeClient(resp("tool_use", tool_use("t1", "list_dir", {})), resp("end_turn", text("ok")))
    assert agent_with(tmp_path, client, hooks).run("ls").final_text == "ok"
    assert "ZeroDivisionError" in warnings[0]


# -- checkpoints ----------------------------------------------------------------

def test_checkpoint_and_restore(tmp_path):
    ws, store = tmp_path / "ws", tmp_path / "store"
    ws.mkdir()
    (ws / "a.txt").write_text("v1")
    (ws / ".venv").mkdir()
    (ws / ".venv" / "big").write_text("ignored")
    cp = Checkpointer(ws, store)
    assert cp.snapshot("first") is not None
    assert cp.snapshot("no change") is None
    (ws / "a.txt").write_text("v2")
    (ws / "new.txt").write_text("created later")
    cp.snapshot("second")

    restored = cp.restore(2)  # back to "first"
    assert restored.label == "first"
    assert (ws / "a.txt").read_text() == "v1" and not (ws / "new.txt").exists()
    assert (ws / ".venv" / "big").exists()  # excluded dirs untouched
    # Undo the restore: checkpoint #2 is now "before restore ..." (state v2).
    cp.restore(2)
    assert (ws / "a.txt").read_text() == "v2" and (ws / "new.txt").exists()


def test_checkpoint_hook_snapshots_before_mutation(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("original")
    cp = Checkpointer(ws, tmp_path / "store")
    hooks = HookManager()
    hooks.register("PreToolUse", cp.hook, matcher="|".join(MUTATING_TOOLS))
    client = FakeClient(
        resp("tool_use", tool_use("t1", "write_file", {"path": "a.txt", "content": "clobbered"})),
        resp("end_turn", text("ok")))
    Agent(claude(client), default_registry(Workspace(ws)), hooks=hooks).run("overwrite")
    assert (ws / "a.txt").read_text() == "clobbered"
    assert "before write_file a.txt" in cp.list()[0].label
    cp.restore(1)
    assert (ws / "a.txt").read_text() == "original"
