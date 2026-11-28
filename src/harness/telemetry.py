"""OpenTelemetry spans, following the GenAI semantic conventions:

    invoke_agent harness            one task (Agent.run)
      chat qwen3:4b                 one model request: tokens, finish reason
      execute_tool read_file        one tool call: name, call id, error
      chat qwen3:4b
      ...

Spans carry metadata only - model, provider, token counts, tool names,
sensitivity level - never prompts, file contents or tool results. A trace
backend is one more place data goes; it should not need a clearance.

Without the `opentelemetry` package (or without a configured SDK) every
call here is a no-op. To export, install the extra and configure it:

    uv sync --extra otel
    [telemetry]
    otlp_endpoint = "http://localhost:4318"     # Jaeger, Langfuse, Phoenix, ...
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

_trace: Any
_tracer: Any
try:
    from opentelemetry import trace as _trace

    _tracer = _trace.get_tracer("harness")
except ImportError:  # pragma: no cover - optional dependency
    _trace = None
    _tracer = None


class _NoSpan:
    def set_attribute(self, *_a: Any) -> None:
        pass

    def set_attributes(self, *_a: Any) -> None:
        pass

    def record_exception(self, *_a: Any) -> None:
        pass


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[Any]:
    if _tracer is None:
        yield _NoSpan()
        return
    attrs = {k: v for k, v in (attributes or {}).items() if v is not None}
    with _tracer.start_as_current_span(name, attributes=attrs) as sp:
        yield sp


def setup(section: dict[str, Any]) -> str | None:
    """Configure the SDK from [telemetry]; returns a status line, or None if off."""
    endpoint = section.get("otlp_endpoint")
    if not endpoint:
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        return "telemetry: install the 'otel' extra (uv sync --extra otel) to export spans"
    provider = TracerProvider(resource=Resource.create({"service.name": section.get("service_name", "harness")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    _trace.set_tracer_provider(provider)
    global _tracer
    _tracer = _trace.get_tracer("harness")
    return f"telemetry: exporting spans to {endpoint}"
