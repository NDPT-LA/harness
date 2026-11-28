import pytest

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.tools.base import ToolRegistry
from harness.tools.memory import MemoryStore, memory_tool


@pytest.fixture
def reg(tmp_path):
    r = ToolRegistry()
    r.register(memory_tool(MemoryStore(tmp_path / "mem")))
    return r


def run(reg, **inp):
    return reg.run("memory", inp)


def test_native_definition(reg):
    assert reg.definitions() == [{"type": "memory_20250818", "name": "memory"}]


def test_create_view_edit_cycle(reg):
    assert not run(reg, command="create", path="/memories/prefs.md", file_text="lang: python\n").is_error
    assert "/memories/prefs.md" in run(reg, command="view", path="/memories").content
    assert not run(reg, command="str_replace", path="/memories/prefs.md",
                   old_str="python", new_str="go").is_error
    assert not run(reg, command="insert", path="/memories/prefs.md", insert_line=0,
                   insert_text="# Prefs").is_error
    view = run(reg, command="view", path="/memories/prefs.md").content
    assert "# Prefs" in view.splitlines()[0] and "lang: go" in view
    assert not run(reg, command="rename", old_path="/memories/prefs.md", new_path="/memories/a/p.md").is_error
    assert not run(reg, command="delete", path="/memories/a").is_error
    assert "(empty)" in run(reg, command="view", path="/memories").content


def test_paths_are_confined(reg):
    assert run(reg, command="view", path="/etc/passwd").is_error
    assert run(reg, command="create", path="/memories/../../x", file_text="x").is_error
    assert run(reg, command="delete", path="/memories").is_error


def test_ambiguous_replace_is_rejected(reg):
    run(reg, command="create", path="/memories/f", file_text="a a")
    assert run(reg, command="str_replace", path="/memories/f", old_str="a", new_str="b").is_error


def test_bad_command_is_error(reg):
    assert run(reg, command="explode", path="/memories").is_error


def test_memory_persists_across_agents(tmp_path):
    store_dir = tmp_path / "mem"
    for task, calls in [("remember", [tool_use("t1", "memory", {
            "command": "create", "path": "/memories/n.md", "file_text": "user likes tabs"})]),
                        ("recall", [tool_use("t2", "memory", {"command": "view", "path": "/memories/n.md"})])]:
        reg = ToolRegistry()
        reg.register(memory_tool(MemoryStore(store_dir)))
        client = FakeClient(resp("tool_use", *calls), resp("end_turn", text("ok")))
        Agent(claude(client), reg).run(task)
    assert "user likes tabs" in client.requests[1]["messages"][-1]["content"][0]["content"]
    assert client.requests[0]["tools"] == [{"type": "memory_20250818", "name": "memory"}]


def test_view_defaults_to_root(reg):
    assert "Directory /memories" in run(reg, command="view").content
    assert "Directory /memories" in run(reg, command="view", path="").content
