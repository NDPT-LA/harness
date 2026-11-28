from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig
from harness.sensitivity import Level
from harness.tools.builtin import Workspace, default_registry


def test_long_result_keeps_head_and_tail_and_can_be_paged(tmp_path):
    body = "\n".join(f"line {i}" for i in range(3000)) + "\n=== 1 failed, 99 passed ==="
    (tmp_path / "log.txt").write_text(body)
    client = FakeClient(
        resp("tool_use", tool_use("t1", "read_file", {"path": "log.txt"})),
        resp("tool_use", tool_use("t2", "read_output", {"id": "out_1", "grep": "failed"})),
        resp("tool_use", tool_use("t3", "read_output", {"id": "out_1", "offset": 1500, "limit": 2})),
        resp("end_turn", text("ok")),
    )
    agent = Agent(claude(client), default_registry(Workspace(tmp_path, max_output=1_000_000)), AgentConfig(offload_chars=2000))
    agent.run("read the log")
    shown = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert len(shown) < 2600 and "line 0" in shown and "1 failed, 99 passed" in shown and "stored as out_1" in shown
    grep = client.requests[2]["messages"][-1]["content"][0]["content"]
    assert "3000: === 1 failed, 99 passed ===" in grep
    page = client.requests[3]["messages"][-1]["content"][0]["content"]
    assert page.startswith("line 1500\nline 1501")


def test_read_output_keeps_the_level(tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "dump.txt").write_text("x\n" * 5000)
    client = FakeClient(resp("tool_use", tool_use("t1", "read_file", {"path": "secrets/dump.txt"})),
                        resp("end_turn", text("ok")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path)), AgentConfig(offload_chars=1000))
    agent.run("read")
    _, level = agent.outputs.outputs["out_1"]
    assert level == Level.RESTRICTED
    out = agent.tools.run("read_output", {"id": "out_1", "limit": 3})
    assert out.level == int(Level.RESTRICTED)


def test_off_by_default(tmp_path):
    agent = Agent(claude(FakeClient()), default_registry(Workspace(tmp_path)))
    assert agent.outputs is None and "read_output" not in agent.tools.tools
