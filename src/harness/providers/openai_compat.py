"""Any OpenAI-compatible Chat Completions endpoint.

One adapter covers local servers (Ollama, LM Studio, vLLM, llama.cpp server)
and cloud APIs that speak the same protocol (OpenAI, Gemini's OpenAI
endpoint, OpenRouter, Groq, DeepSeek, Together, ...). The model must support
tool / function calling.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from harness import text_tools
from harness.providers.base import DeltaCallback
from harness.sensitivity import Level
from harness.tools.base import Tool
from harness.transcript import (
    END,
    MAX_TOKENS,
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


@dataclass
class OpenAIConfig:
    model: str
    max_tokens: int | None = 8192
    temperature: float | None = None
    # For reasoning models (qwen3, gpt-5, gemini 2.5, deepseek-r1 ...):
    # "low" | "medium" | "high" (Ollama also accepts "none"). Small local
    # models can spend the whole max_tokens budget thinking; "low" helps.
    # Leave unset for non-reasoning models (e.g. llama3.2): servers reject it.
    reasoning_effort: str | None = None
    stream: bool = True
    # Ask for a usage chunk at the end of the stream. Turn off for servers
    # that reject `stream_options`.
    stream_usage: bool = True
    # USD per 1M tokens; 0 for local models, None = unknown.
    price_input: float | None = None
    price_output: float | None = None
    # "native": the API's tool/function calling. "text": tools are described in
    # the system prompt and calls parsed from the reply (harness.text_tools) -
    # for models or servers without tool calling. "json": every reply is one
    # JSON action enforced by the server's grammar (response_format
    # json_schema) - malformed calls become impossible; one call per turn.
    tool_calling: str = "native"
    # Context window in tokens. Enables client-side compaction (AgentConfig.
    # compact_ratio). Note Ollama's own default context can be small: raise it
    # with OLLAMA_CONTEXT_LENGTH or a Modelfile `num_ctx`, then set this to match.
    context_window: int | None = None
    # The model accepts images (OpenAI image_url parts). Off by default: many
    # local models are text-only; images then become a short note instead.
    vision: bool = False
    # Extra fields for server-specific options (e.g. {"reasoning_effort": "high"}).
    extra_body: dict[str, Any] = field(default_factory=dict)


class OpenAICompatProvider:
    def __init__(self, client: Any, config: OpenAIConfig, id: str = "openai",
                 clearance: Level = Level.INTERNAL):
        """`client` is `openai.OpenAI(base_url=..., api_key=...)` (or a test fake)."""
        self.client = client
        self.config = config
        self.id = id
        if config.tool_calling not in ("native", "text", "json"):
            raise ValueError("tool_calling must be 'native', 'text' or 'json'")
        self.model = config.model
        self.clearance = clearance
        self.context_window = config.context_window
        self.server_compaction = False

    # -- rendering ----------------------------------------------------------
    @staticmethod
    def _user_text(m: UserMessage) -> str:
        if not m.images:
            return m.text
        names = ", ".join(i.source or i.media_type for i in m.images)
        return f"{m.text}\n\n[{len(m.images)} image(s) omitted - this model does not take images: {names}]"

    def _user_content(self, m: UserMessage) -> Any:
        if not m.images:
            return m.text
        if not self.config.vision:
            return self._user_text(m)
        return [{"type": "text", "text": m.text or "(image)"},
                *({"type": "image_url", "image_url": {"url": f"data:{i.media_type};base64,{i.data}"}}
                  for i in m.images)]

    def render_text_mode(self, system: str, tools: list[Tool], transcript: list[Message]) -> list[dict[str, Any]]:
        json_mode = self.config.tool_calling == "json"
        prompt = text_tools.json_prompt(tools) if json_mode else text_tools.tool_prompt(tools)
        render_calls = text_tools.render_json_action if json_mode else text_tools.render_calls
        render_results = text_tools.render_json_results if json_mode else text_tools.render_results
        out: list[dict[str, Any]] = [{"role": "system", "content": system + prompt}]
        for m in effective_view(transcript):
            if isinstance(m, UserMessage):
                out.append({"role": "user", "content": self._user_text(m)})
            elif isinstance(m, AssistantMessage):
                out.append({"role": "assistant", "content": render_calls(m.text, m.tool_calls) or "(no output)"})
            elif isinstance(m, ToolResultsMessage):
                out.append({"role": "user", "content": render_results(m.results)})
        # Chat templates of many local models require alternating roles.
        merged: list[dict[str, Any]] = []
        for msg in out:
            if merged and msg["role"] == "user" and merged[-1]["role"] == "user":
                merged[-1] = {"role": "user", "content": merged[-1]["content"] + "\n\n" + msg["content"]}
            else:
                merged.append(msg)
        return merged

    def render(self, system: str, transcript: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in effective_view(transcript):
            if isinstance(m, UserMessage):
                out.append({"role": "user", "content": self._user_content(m)})
            elif isinstance(m, AssistantMessage):
                msg: dict[str, Any] = {"role": "assistant", "content": m.text or None}
                if m.tool_calls:
                    same_provider = m.raw_provider == self.id
                    msg["tool_calls"] = []
                    for c in m.tool_calls:
                        call = {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.input, ensure_ascii=False)},
                        }
                        if same_provider and c.extra:
                            call.update(c.extra)  # e.g. Gemini thought signatures, echoed verbatim
                        msg["tool_calls"].append(call)
                if msg["content"] is None and "tool_calls" not in msg:
                    msg["content"] = ""
                out.append(msg)
            elif isinstance(m, ToolResultsMessage):
                for r in m.results:  # one `tool` message per call
                    content = f"ERROR: {r.content}" if r.is_error else r.content
                    out.append({"role": "tool", "tool_call_id": r.tool_call_id, "content": content})
        return out

    @staticmethod
    def tool_definitions(tools: list[Tool]) -> list[dict[str, Any]]:
        defs = []
        for t in sorted(tools, key=lambda t: t.name):
            d = t.definition()
            defs.append({"type": "function", "function": {
                "name": d["name"], "description": d["description"], "parameters": d["input_schema"]}})
        return defs

    def request(self, system: str, tools: list[Tool], transcript: list[Message]) -> dict[str, Any]:
        cfg = self.config
        if cfg.tool_calling == "text":
            req: dict[str, Any] = {"model": cfg.model, "messages": self.render_text_mode(system, tools, transcript),
                                   "stop": ["<tool_result"]}  # don't let the model invent results
        elif cfg.tool_calling == "json":
            req = {"model": cfg.model, "messages": self.render_text_mode(system, tools, transcript),
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "action", "schema": text_tools.action_schema(tools)}}}
        else:
            req = {"model": cfg.model, "messages": self.render(system, transcript)}
            if tools:
                req["tools"] = self.tool_definitions(tools)
        if cfg.max_tokens:
            req["max_tokens"] = cfg.max_tokens
        if cfg.temperature is not None:
            req["temperature"] = cfg.temperature
        if cfg.reasoning_effort:
            req["reasoning_effort"] = cfg.reasoning_effort
        if cfg.stream:
            req["stream"] = True
            if cfg.stream_usage:
                req["stream_options"] = {"include_usage": True}
        if cfg.extra_body:
            req["extra_body"] = cfg.extra_body
        return req

    # -- calling ------------------------------------------------------------
    def complete(self, system, tools, transcript, on_delta: DeltaCallback | None = None) -> Turn:
        req = self.request(system, tools, transcript)
        if self.config.tool_calling == "json" and on_delta:
            # The raw JSON is not for the user: show thinking only, and the
            # final answer once it is parsed.
            outer = on_delta
            on_delta = lambda kind, t: outer(kind, t) if kind == "thinking" else None  # noqa: E731
        if self.config.stream:
            text, raw_calls, finish, usage = self._consume_stream(self.client.chat.completions.create(**req), on_delta)
        else:
            resp = self.client.chat.completions.create(**req)
            choice = resp.choices[0]
            text = choice.message.content or ""
            raw_calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments or "",
                          "extra": _extras(c)} for c in (choice.message.tool_calls or [])]
            finish = choice.finish_reason
            usage = _usage(getattr(resp, "usage", None))

        calls = [_parse_call(i, c) for i, c in enumerate(raw_calls)]
        if self.config.tool_calling == "text":
            text, calls = text_tools.parse_tool_calls(text)
        elif self.config.tool_calling == "json":
            text, calls = text_tools.parse_json_action(text)
            if text and on_delta:
                outer("text", text)
        if finish == "length":
            stop = MAX_TOKENS
        elif finish == "content_filter":
            stop = REFUSAL
        elif calls:
            # Some local servers report "stop" even when they returned tool calls.
            stop = TOOL_USE
        else:
            stop = END
        return Turn(text.strip(), calls, stop, usage)

    @staticmethod
    def _consume_stream(stream: Any, on_delta: DeltaCallback | None):
        text_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        finish = None
        usage = Usage()
        for chunk in stream:
            if getattr(chunk, "usage", None):
                usage = _usage(chunk.usage)
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            # Reasoning models on vLLM / Ollama / DeepSeek stream their reasoning
            # in a side field; show it, but never send it back.
            reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
            if reasoning and on_delta:
                on_delta("thinking", reasoning)
            if delta.content:
                text_parts.append(delta.content)
                if on_delta:
                    on_delta("text", delta.content)
            for tc in delta.tool_calls or []:
                slot: dict[str, Any] = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": "", "extra": {}})
                slot["extra"].update(_extras(tc))
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
            if choice.finish_reason:
                finish = choice.finish_reason
        return "".join(text_parts), [calls[i] for i in sorted(calls)], finish, usage

    quality: float | None = None  # 0..1, e.g. eval pass rate; used by cost routing

    def prices(self) -> tuple[float, float] | None:
        cfg = self.config
        if cfg.price_input is None or cfg.price_output is None:
            return None
        return (cfg.price_input, cfg.price_output)

    def cost(self, usage: Usage) -> float | None:
        cfg = self.config
        if cfg.price_input is None or cfg.price_output is None:
            return None
        return (usage.input_tokens * cfg.price_input + usage.output_tokens * cfg.price_output) / 1_000_000

    def count_tokens(self, system, tools, transcript) -> int | None:
        return None


def _usage(u: Any) -> Usage:
    if u is None:
        return Usage()
    details = getattr(u, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    prompt = getattr(u, "prompt_tokens", 0) or 0
    return Usage(input_tokens=prompt - cached, output_tokens=getattr(u, "completion_tokens", 0) or 0,
                 cache_read_input_tokens=cached)


_STANDARD_CALL_FIELDS = {"id", "index", "type", "function"}


def _extras(tool_call: Any) -> dict[str, Any]:
    """Non-standard fields on a tool call (the SDK keeps them in model_extra)."""
    extra = getattr(tool_call, "model_extra", None) or {}
    return {k: v for k, v in extra.items() if k not in _STANDARD_CALL_FIELDS and v is not None}


def _parse_call(index: int, raw: dict[str, Any]) -> ToolCall:
    call_id = raw.get("id") or f"call_{index}"
    args = raw.get("arguments") or "{}"
    extra = raw.get("extra") or None
    try:
        parsed = json.loads(args)
        if not isinstance(parsed, dict):
            raise ValueError("arguments must be a JSON object")
        return ToolCall(call_id, raw.get("name", ""), parsed, extra=extra)
    except ValueError as exc:
        return ToolCall(call_id, raw.get("name", ""), {}, parse_error=f"{exc}: {args[:500]}", extra=extra)
