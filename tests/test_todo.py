from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.hooks import HookManager
from harness.tools.builtin import Workspace, default_registry
from harness.tools.todo import TodoList, install, todo_tool


def setup(tmp_path, client, remind_every=6):
    todo, hooks = TodoList(), HookManager()
    install(hooks, todo, remind_every)
    tools = default_registry(Workspace(tmp_path))
    tools.register(todo_tool(todo))
    return Agent(claude(client), tools, hooks=hooks), todo


def plan(*pairs):
    return {"items": [{"text": t, "status": s} for t, s in pairs]}


def last_user_text(req):
    c = req["messages"][-1]["content"]
    return c if isinstance(c, str) else " ".join(str(b.get("text", b.get("content", ""))) for b in c)


def test_stop_with_open_steps_is_refused_once(tmp_path):
    client = FakeClient(
        resp("tool_use", tool_use("t1", "todo_write", plan(("read", "done"), ("fix", "pending")))),
        resp("end_turn", text("done")),
        resp("tool_use", tool_use("t2", "todo_write", plan(("read", "done"), ("fix", "done")))),
        resp("end_turn", text("really done")),
    )
    agent, todo = setup(tmp_path, client)
    assert agent.run("do it").final_text == "really done"
    assert "[ ] fix" in last_user_text(client.requests[2])
    assert not todo.open


def test_gate_fires_only_once_per_task(tmp_path):
    client = FakeClient(
        resp("tool_use", tool_use("t1", "todo_write", plan(("fix", "pending")))),
        resp("end_turn", text("done")),
        resp("end_turn", text("I could not fix it")),
    )
    agent, _ = setup(tmp_path, client)
    assert agent.run("do it").final_text == "I could not fix it"


def test_old_plan_does_not_block_a_new_task(tmp_path):
    client = FakeClient(
        resp("tool_use", tool_use("t1", "todo_write", plan(("fix", "pending")))),
        resp("end_turn", text("done")), resp("end_turn", text("stopping")),
        resp("end_turn", text("answer to another question")),
    )
    agent, _ = setup(tmp_path, client)
    agent.run("do it")
    assert agent.run("unrelated question").final_text == "answer to another question"
    assert len(client.requests) == 4


def test_reminder_after_calls_without_update(tmp_path):
    client = FakeClient(
        resp("tool_use", tool_use("t1", "todo_write", plan(("a", "in_progress"), ("b", "pending")))),
        resp("tool_use", tool_use("t2", "list_dir", {})),
        resp("tool_use", tool_use("t3", "list_dir", {"path": "."})),
        resp("tool_use", tool_use("t4", "todo_write", plan(("a", "done"), ("b", "done")))),
        resp("end_turn", text("ok")),
    )
    agent, _ = setup(tmp_path, client, remind_every=2)
    agent.run("go")
    assert "[plan]" not in str(client.requests[2]["messages"][-1])
    assert "[plan] Your current plan" in str(client.requests[3]["messages"][-1])
