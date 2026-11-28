import pytest

from fakes import FakeClient, claude, resp, text, tool_use

from harness import telemetry
from harness.agent import Agent
from harness.tools.builtin import Workspace, default_registry

sdk = pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402


def test_spans_nest_and_carry_no_content(tmp_path, monkeypatch):
    exporter = InMemorySpanExporter()
    provider = sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "_tracer", provider.get_tracer("test"))
    (tmp_path / "a.txt").write_text("TOP SECRET CONTENT")
    (tmp_path / "b.txt").write_text("more")
    client = FakeClient(resp("tool_use", tool_use("t1", "read_file", {"path": "a.txt"}),
                             tool_use("t2", "read_file", {"path": "b.txt"})),
                        resp("end_turn", text("it says TOP SECRET CONTENT")))
    Agent(claude(client), default_registry(Workspace(tmp_path))).run("read a.txt and b.txt")
    spans = {s.name: s for s in exporter.get_finished_spans()}
    names = [s.name for s in exporter.get_finished_spans()]
    assert names.count("execute_tool read_file") == 2 and sum(n.startswith("chat ") for n in names) == 2
    root = spans["invoke_agent harness"]
    for s in exporter.get_finished_spans():
        if s is not root:
            assert s.parent is not None and s.parent.span_id == root.context.span_id  # threads nest too
        assert "TOP SECRET" not in str(dict(s.attributes))
    chat = next(s for s in exporter.get_finished_spans() if s.name.startswith("chat "))
    assert chat.attributes["gen_ai.usage.input_tokens"] == 10 and chat.attributes["gen_ai.operation.name"] == "chat"
    assert root.attributes["harness.stop_reason"] == "end_turn"


def test_noop_without_sdk(monkeypatch):
    monkeypatch.setattr(telemetry, "_tracer", None)
    with telemetry.span("x", {"a": 1}) as sp:
        sp.set_attribute("b", 2)
