"""Offline tests: a scripted fake client stands in for the Claude API."""

from types import SimpleNamespace as NS

from harness.agent import Agent, AgentConfig
from harness.tools.builtin import Workspace, default_registry


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def resp(stop_reason, *content):
    return NS(stop_reason=stop_reason, content=list(content),
              usage=NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0,
                       cache_creation_input_tokens=0))


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        # Snapshot messages: the agent keeps appending to the same list.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.responses.pop(0)


def make_agent(tmp_path, client, **kw):
    return Agent(client, default_registry(Workspace(tmp_path)), AgentConfig(), **kw)


def test_plain_answer(tmp_path):
    client = FakeClient(resp("end_turn", text("hello")))
    result = make_agent(tmp_path, client).run("hi")
    assert result.final_text == "hello"
    assert result.turns == 1
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"}
    assert {t["name"] for t in req["tools"]} == {"list_dir", "read_file", "write_file", "run_shell"}


def test_parallel_tool_results_go_in_one_message(tmp_path):
    (tmp_path / "a.txt").write_text("AAA")
    client = FakeClient(
        resp("tool_use", tool_use("t1", "read_file", {"path": "a.txt"}),
             tool_use("t2", "list_dir", {"path": "."})),
        resp("end_turn", text("done")),
    )
    result = make_agent(tmp_path, client).run("look")
    assert result.final_text == "done"
    results_msg = client.requests[1]["messages"][-1]
    assert results_msg["role"] == "user"
    assert [r["tool_use_id"] for r in results_msg["content"]] == ["t1", "t2"]
    assert results_msg["content"][0]["content"] == "AAA"


def test_invalid_input_and_escape_become_error_results(tmp_path):
    client = FakeClient(
        resp("tool_use", tool_use("t1", "read_file", {}),
             tool_use("t2", "read_file", {"path": "../../etc/passwd"}),
             tool_use("t3", "nope", {})),
        resp("end_turn", text("ok")),
    )
    make_agent(tmp_path, client).run("x")
    results = client.requests[1]["messages"][-1]["content"]
    assert all(r.get("is_error") for r in results)
    assert "escapes the workspace" in results[1]["content"]


def test_denied_tool_is_not_run(tmp_path):
    client = FakeClient(
        resp("tool_use", tool_use("t1", "write_file", {"path": "x.txt", "content": "hi"})),
        resp("end_turn", text("ok")),
    )
    make_agent(tmp_path, client, approver=lambda *_: False).run("write")
    assert not (tmp_path / "x.txt").exists()
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_max_tokens_does_not_run_truncated_tool(tmp_path):
    client = FakeClient(resp("max_tokens", tool_use("t1", "write_file", {"path": "x.txt", "content": "par"})))
    agent = make_agent(tmp_path, client)
    result = agent.run("write")
    assert result.stop_reason == "max_tokens"
    assert not (tmp_path / "x.txt").exists()
    assert agent.messages[-1]["content"][0]["tool_use_id"] == "t1"


def test_max_turns_bounds_the_loop(tmp_path):
    looping = [resp("tool_use", tool_use(f"t{i}", "list_dir", {})) for i in range(5)]
    agent = Agent(FakeClient(*looping), default_registry(Workspace(tmp_path)), AgentConfig(max_turns=3))
    result = agent.run("loop")
    assert result.stop_reason == "max_turns"
    assert result.turns == 3
