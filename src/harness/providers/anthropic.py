"""Claude via the Anthropic Messages API (beta namespace).

Claude-specific behaviour lives here: adaptive thinking, effort, prompt
caching, server-side compaction / context editing, refusal fallbacks, eager
tool-input streaming and Anthropic-defined tools (memory).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harness.pricing import PRICES, cost_from_price
from harness.providers.base import DeltaCallback
from harness.sensitivity import Level
from harness.tools.base import Tool
from harness.transcript import (
    END,
    MAX_TOKENS,
    PAUSE,
    REFUSAL,
    TOOL_USE,
    AssistantMessage,
    Message,
    ToolCall,
    ToolResultsMessage,
    Turn,
    Usage,
    UserMessage,
    effective_view,
)

_STOP = {
    "end_turn": END,
    "stop_sequence": END,
    "tool_use": TOOL_USE,
    "max_tokens": MAX_TOKENS,
    "refusal": REFUSAL,
    "pause_turn": PAUSE,
    "compaction": PAUSE,
}


@dataclass
class AnthropicConfig:
    model: str = "claude-opus-5-5"
    max_tokens: int = 64_000  # fine when streaming; keep ~16K if stream=False
    effort: str = "high"  # low | medium | high | xhigh | max (Opus 5.5 defaults to medium)
    stream: bool = True
    thinking_display: str = "summarized"  # or "omitted"
    json_retries: int = 2
    # Server-side refusal fallback (beta): on a policy decline the API re-runs
    # the request on a fallback model chosen by refusal category.
    use_fallbacks: bool = True
    # Server-side context management; history on our side stays append-only.
    compaction_trigger: int | None = 150_000
    clear_tool_results_trigger: int | None = None
    keep_tool_uses: int = 5


class AnthropicProvider:
    def __init__(
        self,
        client: Any,
        config: AnthropicConfig | None = None,
        id: str = "claude",
        clearance: Level = Level.INTERNAL,
    ):
        """`client` is `anthropic.Anthropic().beta.messages` (or a test fake)."""
        self.client = client
        self.config = config or AnthropicConfig()
        self.id = id
        self.model = self.config.model
        self.clearance = clearance
        self.context_window = 1_000_000
        # With server-side compaction on, the API compacts; skip the client one.
        self.server_compaction = self.config.compaction_trigger is not None

    # -- rendering ----------------------------------------------------------
    def render(self, transcript: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in effective_view(transcript):
            if isinstance(m, UserMessage):
                if m.images:
                    out.append({"role": "user", "content": [
                        *({"type": "image", "source": {"type": "base64", "media_type": i.media_type, "data": i.data}}
                          for i in m.images),
                        {"type": "text", "text": m.text or "(image)"}]})
                else:
                    out.append({"role": "user", "content": m.text})
            elif isinstance(m, AssistantMessage):
                if m.raw is not None and m.raw_provider == self.id:
                    out.append({"role": "assistant", "content": m.raw})  # unchanged
                    continue
                blocks: list[dict[str, Any]] = []
                if m.text:
                    blocks.append({"type": "text", "text": m.text})
                for c in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
                out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no output)"}]})
            elif isinstance(m, ToolResultsMessage):
                content = []
                for r in m.results:
                    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": r.tool_call_id,
                                             "content": r.content}
                    if r.is_error:
                        block["is_error"] = True
                    content.append(block)
                out.append({"role": "user", "content": content})
        return out

    def tool_definitions(self, tools: list[Tool]) -> list[dict[str, Any]]:
        defs = []
        for t in sorted(tools, key=lambda t: t.name):  # stable order keeps the cache prefix
            if t.native_definition is not None:
                defs.append(dict(t.native_definition))
                continue
            d = t.definition()
            if self.config.stream:
                # Eager input streaming: tool JSON streams as generated and is
                # not validated server-side - ToolRegistry validates it.
                d["eager_input_streaming"] = True
            defs.append(d)
        return defs

    def _context_edits(self) -> list[dict[str, Any]]:
        cfg = self.config
        edits: list[dict[str, Any]] = []
        if cfg.clear_tool_results_trigger:
            edits.append({
                "type": "clear_tool_uses_20250919",
                "trigger": {"type": "input_tokens", "value": cfg.clear_tool_results_trigger},
                "keep": {"type": "tool_uses", "value": cfg.keep_tool_uses},
            })
        if cfg.compaction_trigger:
            edits.append({
                "type": "compact_20260112",
                "trigger": {"type": "input_tokens", "value": cfg.compaction_trigger},
            })
        return edits

    def request(self, system: str, tools: list[Tool], transcript: list[Message]) -> dict[str, Any]:
        cfg = self.config
        req: dict[str, Any] = {
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "system": system,
            "tools": self.tool_definitions(tools),
            "messages": self.render(transcript),
            "thinking": {"type": "adaptive", "display": cfg.thinking_display},
            "output_config": {"effort": cfg.effort},
            "cache_control": {"type": "ephemeral"},  # automatic prompt caching
        }
        betas: list[str] = []
        if cfg.use_fallbacks:
            betas.append("server-side-fallback-2026-07-01")
            req["fallbacks"] = "default"
        edits = self._context_edits()
        if edits:
            req["context_management"] = {"edits": edits}
            if any(e["type"] == "clear_tool_uses_20250919" for e in edits):
                betas.append("context-management-2025-06-27")
            if any(e["type"] == "compact_20260112" for e in edits):
                betas.append("compact-2026-01-12")
        if betas:
            req["betas"] = betas
        return req

    # -- calling ------------------------------------------------------------
    def _call(self, req: dict[str, Any], on_delta: DeltaCallback | None) -> Any:
        if not self.config.stream:
            return self.client.create(**req)
        attempts = 0
        while True:
            try:
                with self.client.stream(**req) as stream:
                    for event in stream:
                        if event.type == "content_block_delta" and on_delta:
                            if event.delta.type == "text_delta":
                                on_delta("text", event.delta.text)
                            elif event.delta.type == "thinking_delta":
                                on_delta("thinking", event.delta.thinking)
                    return stream.get_final_message()
            except ValueError:
                # The SDK could not parse a streamed tool input at all; the
                # tool_use block never completed, so re-issue the turn
                # (bounded). API errors are not ValueError and propagate.
                attempts += 1
                if attempts > self.config.json_retries:
                    raise

    def complete(self, system, tools, transcript, on_delta=None) -> Turn:
        response = self._call(self.request(system, tools, transcript), on_delta)
        content = response.content
        text = "\n".join(b.text for b in content if getattr(b, "type", None) == "text").strip()
        calls = [ToolCall(b.id, b.name, b.input) for b in content if getattr(b, "type", None) == "tool_use"]
        u = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_input_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )
        return Turn(text, calls, _STOP.get(response.stop_reason, END), usage, raw=content)

    quality: float | None = None  # 0..1, e.g. eval pass rate; used by cost routing

    def prices(self) -> tuple[float, float] | None:
        p = PRICES.get(self.model)
        return (p.input, p.output) if p else None

    def cost(self, usage: Usage) -> float | None:
        price = PRICES.get(self.model)
        return cost_from_price(price, usage) if price else None

    def count_tokens(self, system, tools, transcript) -> int | None:
        req = self.request(system, tools, transcript)
        keep = ("model", "system", "tools", "messages", "thinking", "betas", "context_management")
        return self.client.count_tokens(**{k: v for k, v in req.items() if k in keep}).input_tokens
