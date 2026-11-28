"""Session persistence, resume, and client-side compaction."""

import json

from fakes import FakeClient, claude, resp, text, tool_use
from test_routing import FakeOpenAI, local_provider

from harness.agent import Agent, AgentConfig
from harness.providers.openai_compat import OpenAICompatProvider, OpenAIConfig
from harness.sensitivity import Level
from harness.sessions import SessionStore
from harness.tools.builtin import Workspace, default_registry
from harness.transcript import CompactionMessage, UserMessage, AssistantMessage, effective_view


def test_session_round_trip_and_resume(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha")
    store = SessionStore(tmp_path / "sessions")
    writer = store.create(workspace=str(ws))
    client = FakeClient(resp("tool_use", text("reading"), tool_use("t1", "read_file", {"path": "a.txt"})),
                        resp("end_turn", text("it says alpha")))
    Agent(claude(client), default_registry(Workspace(ws)), session=writer).run("what is in a.txt?")

    data = store.load("last")
    assert data.meta["workspace"] == str(ws)
    assert [type(m).__name__ for m in data.transcript] == [
        "UserMessage", "AssistantMessage", "ToolResultsMessage", "AssistantMessage"]

    # Resume: the next request carries the whole earlier conversation.
    client2 = FakeClient(resp("end_turn", text("yes")))
    agent = Agent(claude(client2), default_registry(Workspace(ws)), session=store.writer_for(data.id))
    agent.restore(data)
    agent.run("did it say alpha?")
    msgs = client2.requests[0]["messages"]
    assert len(msgs) == 5 and msgs[0]["content"] == "what is in a.txt?"
    assert msgs[2]["content"][0]["content"] == "alpha"
    assert len(store.load(data.id).transcript) == 6  # appended to the same file


def test_resumed_session_keeps_its_sensitivity(tmp_path):
    store = SessionStore(tmp_path / "s")
    w = store.create()
    local_client = FakeOpenAI(("ok", [], "stop"))
    Agent(local_provider(local_client), default_registry(Workspace(tmp_path)), session=w).run(
        "my password: hunter2hunter2")
    cloud_client = FakeClient()
    agent = Agent(claude(cloud_client, clearance=Level.INTERNAL), default_registry(Workspace(tmp_path)))
    agent.restore(store.load(w.id))
    assert agent.level is Level.RESTRICTED
    assert agent.run("continue").stop_reason == "blocked" and cloud_client.requests == []


def test_session_file_is_private_and_survives_a_torn_line(tmp_path):
    store = SessionStore(tmp_path / "s")
    w = store.create()
    w.message(UserMessage("hi"))
    assert (w.path.stat().st_mode & 0o777) == 0o600
    with w.path.open("a") as f:
        f.write('{"type": "message", "mess')  # crash mid-write
    assert [m.text for m in store.load(w.id).transcript] == ["hi"]


def test_raw_claude_blocks_survive_serialization(tmp_path):
    from anthropic.types import TextBlock, ToolUseBlock
    store = SessionStore(tmp_path / "s")
    w = store.create()
    raw = [TextBlock(type="text", text="hi"), ToolUseBlock(type="tool_use", id="t1", name="x", input={"a": 1})]
    w.message(AssistantMessage("hi", [], raw, "claude"))
    back = store.load(w.id).transcript[0]
    assert back.raw == [{"type": "text", "text": "hi"}, {"type": "tool_use", "id": "t1", "name": "x", "input": {"a": 1}}]


def test_effective_view_applies_compaction():
    t = [UserMessage("task"), AssistantMessage("a1"), UserMessage("more"), AssistantMessage("a2"),
         UserMessage("latest"), CompactionMessage("did a1 and a2", keep_from=4)]
    view = effective_view(t)
    assert len(view) == 1 and isinstance(view[0], UserMessage)
    assert view[0].text.startswith("task") and "did a1 and a2" in view[0].text and view[0].text.endswith("latest")


def test_client_side_compaction_when_context_fills(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    # FakeOpenAI reports 20 prompt tokens per request; window 20 -> compact at 16.
    client = FakeOpenAI(
        ("", [("c1", "read_file", '{"path": "a.txt"}')], "tool_calls"),
        ("SUMMARY: read a.txt, it contains x", [], "stop"),   # the compaction call
        ("done", [], "stop"),
    )
    provider = OpenAICompatProvider(client, OpenAIConfig(model="m", context_window=20, price_input=0,
                                                         price_output=0), id="local", clearance=Level.RESTRICTED)
    agent = Agent(provider, default_registry(Workspace(tmp_path)))
    result = agent.run("read a.txt")
    assert result.final_text == "done"
    assert "Do not call any tools" in client.requests[1]["messages"][-1]["content"]
    final_msgs = client.requests[2]["messages"]
    # system, user(task + summary), assistant(tool call), tool result
    assert [m["role"] for m in final_msgs] == ["system", "user", "assistant", "tool"]
    assert "SUMMARY: read a.txt" in final_msgs[1]["content"]
    assert any(isinstance(m, CompactionMessage) for m in agent.transcript)


def test_no_client_compaction_without_a_window(tmp_path):
    client = FakeOpenAI(("a", [], "stop"), ("b", [], "stop"))
    agent = Agent(local_provider(client), default_registry(Workspace(tmp_path)))
    agent.run("one")
    agent.run("two")
    assert len(client.requests) == 2


def test_empty_session_leaves_no_file(tmp_path):
    store = SessionStore(tmp_path / "s")
    w = store.create(workspace="x")
    assert not w.path.exists() and store.list() == []
    w.message(UserMessage("hi"))
    assert store.load(w.id).meta["workspace"] == "x"
