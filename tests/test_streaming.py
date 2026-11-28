from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig, Usage
from harness.pricing import cost_usd
from harness.tools.builtin import Workspace, default_registry


def test_streamed_deltas_reach_callback(tmp_path):
    chunks = []
    agent = Agent(claude(FakeClient(resp("end_turn", text("hel"), text("lo")))),
                  default_registry(Workspace(tmp_path)),
                  on_delta=lambda kind, c: chunks.append((kind, c)))
    agent.run("hi")
    assert chunks == [("text", "hel"), ("text", "lo")]


def test_streaming_marks_tools_eager(tmp_path):
    client = FakeClient(resp("end_turn", text("ok")))
    Agent(claude(client), default_registry(Workspace(tmp_path))).run("hi")
    assert all(t["eager_input_streaming"] for t in client.requests[0]["tools"])


def test_non_streaming_has_no_eager_flag(tmp_path):
    client = FakeClient(resp("end_turn", text("ok")))
    Agent(claude(client, stream=False), default_registry(Workspace(tmp_path))).run("hi")
    assert "eager_input_streaming" not in client.requests[0]["tools"][0]


def test_unparseable_tool_json_is_retried(tmp_path):
    client = FakeClient(ValueError("bad json"), resp("end_turn", text("ok")))
    result = Agent(claude(client), default_registry(Workspace(tmp_path))).run("hi")
    assert result.final_text == "ok"
    assert len(client.requests) == 2


def test_cost():
    u = Usage(input_tokens=1_000_000, output_tokens=100_000)
    assert cost_usd("claude-opus-5-5", u) == 4.0 + 2.0
    assert cost_usd("unknown-model", u) is None
