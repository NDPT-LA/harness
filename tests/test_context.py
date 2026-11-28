from fakes import FakeClient, claude, resp, text

from harness.agent import Agent, AgentConfig
from harness.tools.builtin import Workspace, default_registry


def first_request(tmp_path, **cfg):
    client = FakeClient(resp("end_turn", text("ok")))
    Agent(claude(client, **cfg), default_registry(Workspace(tmp_path))).run("hi")
    return client.requests[0]


def test_compaction_on_by_default(tmp_path):
    req = first_request(tmp_path)
    assert req["context_management"]["edits"] == [
        {"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 150_000}}
    ]
    assert "compact-2026-01-12" in req["betas"]


def test_context_editing_opt_in(tmp_path):
    req = first_request(tmp_path, clear_tool_results_trigger=80_000, compaction_trigger=None)
    (edit,) = req["context_management"]["edits"]
    assert edit["type"] == "clear_tool_uses_20250919"
    assert edit["keep"] == {"type": "tool_uses", "value": 5}
    assert req["betas"] == ["server-side-fallback-2026-07-01", "context-management-2025-06-27"]


def test_everything_off(tmp_path):
    req = first_request(tmp_path, compaction_trigger=None, use_fallbacks=False)
    assert "context_management" not in req and "betas" not in req


def test_compaction_block_is_kept_in_history(tmp_path):
    from types import SimpleNamespace as NS
    compaction = NS(type="compaction", content="summary of earlier turns")
    client = FakeClient(resp("end_turn", compaction, text("ok")), resp("end_turn", text("again")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path)))
    agent.run("one")
    agent.run("two")
    # The compaction block goes back to the API untouched on the next request.
    assert client.requests[1]["messages"][1]["content"][0] is compaction
