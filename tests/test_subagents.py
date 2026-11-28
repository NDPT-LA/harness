import threading
import time

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.subagents import SUBAGENT_SYSTEM, UsageSink, delegate_tool
from harness.tools.base import Tool, ToolRegistry
from harness.tools.builtin import ReadFileInput, Workspace, default_registry


def read_only(tmp_path):
    def make():
        full = default_registry(Workspace(tmp_path))
        reg = ToolRegistry()
        for name in ("list_dir", "read_file"):
            reg.register(full.tools[name])
        return reg
    return make


class RoutingClient:
    """Lead and sub-agents share one client; route by system prompt."""

    def __init__(self, lead, sub):
        self.lead, self.sub = lead, sub
        self._lock = threading.Lock()

    def stream(self, **kw):
        with self._lock:
            target = self.sub if kw["system"] == SUBAGENT_SYSTEM else self.lead
            return target.stream(**kw)


def test_delegate_returns_report_and_isolates_context(tmp_path):
    (tmp_path / "notes.txt").write_text("secret sauce")
    sub = FakeClient(
        resp("tool_use", tool_use("s1", "read_file", {"path": "notes.txt"})),
        resp("end_turn", text("REPORT: notes.txt says secret sauce"), input_tokens=7),
    )
    lead = FakeClient(
        resp("tool_use", tool_use("t1", "delegate", {"task": "summarize notes.txt"})),
        resp("end_turn", text("done")),
    )
    client = RoutingClient(lead, sub)
    sink = UsageSink()
    reg = ToolRegistry()
    reg.register(delegate_tool(claude(client), read_only(tmp_path), sink=sink))
    Agent(claude(client), reg).run("what is in notes?")

    # The lead sees only the report, not the file contents tool_result.
    lead_result = lead.requests[1]["messages"][-1]["content"][0]["content"]
    assert lead_result == "REPORT: notes.txt says secret sauce"
    # The sub-agent started from a blank conversation with just the task.
    assert sub.requests[0]["messages"] == [{"role": "user", "content": "summarize notes.txt"}]
    assert {t["name"] for t in sub.requests[0]["tools"]} == {"list_dir", "read_file"}
    assert sink.runs == 1 and sink.usage.input_tokens == 10 + 7


def test_parallel_safe_tools_run_concurrently():
    active, peak = [0], [0]
    lock = threading.Lock()

    def slow(_args):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return "ok"

    reg = ToolRegistry()
    reg.register(Tool("slow", "slow", ReadFileInput, slow, parallel_safe=True))
    client = FakeClient(
        resp("tool_use", *[tool_use(f"t{i}", "slow", {"path": "x"}) for i in range(4)]),
        resp("end_turn", text("ok")),
    )
    Agent(claude(client), reg).run("go")
    assert peak[0] > 1
    ids = [r["tool_use_id"] for r in client.requests[1]["messages"][-1]["content"]]
    assert ids == ["t0", "t1", "t2", "t3"]  # original order preserved


def test_subagent_cannot_delegate(tmp_path):
    reg = ToolRegistry()

    def make():
        r = ToolRegistry()
        r.register(delegate_tool(None, ToolRegistry))
        return r

    reg.register(delegate_tool(None, make))
    out = reg.run("delegate", {"task": "x"})
    assert out.is_error and "must not include delegate" in out.content
