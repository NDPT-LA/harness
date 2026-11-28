"""Wire formats for the gateway: OpenAI Chat Completions and Anthropic
Messages, to and from the harness's provider-neutral transcript.

The point of going through the neutral form: a client speaking one API can
be served by a provider speaking the other. Claude Code (Anthropic format)
can be answered by a local model behind Ollama (OpenAI format) when the
conversation is too sensitive for the cloud - the providers already know
how to render the neutral transcript for their own API.

What does not survive the trip: images, prompt-cache hints, sampling
settings (each provider uses its configured ones), and thinking blocks
(not sent to clients). Provider-only data the client cannot echo back -
Anthropic thinking blocks, Gemini thought signatures - is cached by the
gateway and re-attached when the client sends the turn back (TurnCache).
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from harness.tools.base import Tool
from harness.transcript import (
    END,
    MAX_TOKENS,
    REFUSAL,
    TOOL_USE,
    AssistantMessage,
    Image,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    Turn,
    UserMessage,
)


@dataclass
class Request:
    system: str
    transcript: list[Message]
    tools: list[Tool]
    stream: bool
    model: str
    texts: list[str] = field(default_factory=list)  # every piece of text, for classification


def schema_tool(name: str, description: str, schema: dict[str, Any] | None) -> Tool:
    def never(_args: Any) -> str:
        raise RuntimeError("gateway tools are executed by the client")

    return Tool(name, description or "", None, never, json_schema=schema or {"type": "object", "properties": {}})


class TurnCache:
    """Assistant turns as the provider returned them, keyed by their tool
    call ids (or text), so provider-only data survives a client round trip."""

    def __init__(self, size: int = 2000):
        self.size = size
        self._d: OrderedDict[str, tuple[Any, str | None, dict[str, dict]]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(text: str, calls: list[ToolCall]) -> str:
        return "calls:" + ",".join(c.id for c in calls) if calls else "text:" + text.strip()[:500]

    def put(self, turn: Turn, provider_id: str) -> None:
        with self._lock:
            self._d[self.key(turn.text, turn.tool_calls)] = (
                turn.raw, provider_id, {c.id: c.extra for c in turn.tool_calls if c.extra})
            while len(self._d) > self.size:
                self._d.popitem(last=False)

    def restore(self, m: AssistantMessage) -> AssistantMessage:
        with self._lock:
            hit = self._d.get(self.key(m.text, m.tool_calls))
        if not hit:
            return m
        raw, pid, extras = hit
        calls = [ToolCall(c.id, c.name, c.input, c.parse_error, extras.get(c.id) or c.extra) for c in m.tool_calls]
        return AssistantMessage(m.text, calls, raw, pid, m.level)


def _parse_args(raw: Any) -> tuple[dict, str | None]:
    if isinstance(raw, dict):
        return raw, None
    try:
        val = json.loads(raw or "{}")
        return (val, None) if isinstance(val, dict) else ({}, "arguments are not an object")
    except ValueError as exc:
        return {}, str(exc)


def images_of(content: Any) -> list[Image]:
    """Inline (base64) images from OpenAI or Anthropic content parts. Images
    given by URL are not fetched (the gateway does not make requests on a
    client's behalf); they are noted in the text instead."""
    out: list[Image] = []
    if not isinstance(content, list):
        return out
    for p in content:
        if not isinstance(p, dict):
            continue
        if p.get("type") == "image_url":
            url = str((p.get("image_url") or {}).get("url", ""))
            m = re.match(r"data:(image/[\w.+-]+);base64,(.*)", url, re.S)
            if m:
                out.append(Image(m.group(1), m.group(2), "client image"))
        elif p.get("type") == "image":
            src = p.get("source") or {}
            if src.get("type") == "base64" and src.get("data"):
                out.append(Image(str(src.get("media_type", "image/png")), str(src["data"]), "client image"))
    return out


def _text_of(content: Any) -> str:
    """OpenAI/Anthropic content: a string or a list of parts; text parts only."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, dict):
            if p.get("type") in ("text", "input_text", "output_text"):
                parts.append(str(p.get("text", "")))
            elif p.get("type") in ("image_url", "image", "input_image") and not images_of([p]):
                parts.append("[image by URL omitted by the gateway]")
    return "\n".join(parts)


def _push_results(out: list[Message], results: list[ToolResult]) -> None:
    if out and isinstance(out[-1], ToolResultsMessage):
        out[-1] = ToolResultsMessage(out[-1].results + results)
    else:
        out.append(ToolResultsMessage(results))


# -- OpenAI Chat Completions ------------------------------------------------------
def parse_openai(body: dict, cache: TurnCache) -> Request:
    system: list[str] = []
    out: list[Message] = []
    texts: list[str] = []
    for m in body.get("messages", []):
        role = m.get("role")
        text = _text_of(m.get("content"))
        if text:
            texts.append(text)
        if role in ("system", "developer"):
            system.append(text)
        elif role == "user":
            out.append(UserMessage(text, images=images_of(m.get("content"))))
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function", {})
                args, err = _parse_args(fn.get("arguments"))
                texts.append(json.dumps(args, ensure_ascii=False))
                calls.append(ToolCall(c.get("id", ""), fn.get("name", ""), args, err))
            out.append(cache.restore(AssistantMessage(text, calls)))
        elif role == "tool":
            _push_results(out, [ToolResult(m.get("tool_call_id", ""), text)])
    tools = [schema_tool(t["function"]["name"], t["function"].get("description", ""), t["function"].get("parameters"))
             for t in body.get("tools") or [] if t.get("type", "function") == "function" and "function" in t]
    return Request("\n\n".join(s for s in system if s), out, tools, bool(body.get("stream")),
                   str(body.get("model", "")), texts)


_OPENAI_FINISH = {END: "stop", TOOL_USE: "tool_calls", MAX_TOKENS: "length", REFUSAL: "content_filter"}


def openai_response(turn: Turn, model: str) -> dict:
    msg: dict[str, Any] = {"role": "assistant", "content": turn.text or None}
    if turn.tool_calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.name, "arguments": json.dumps(c.input, ensure_ascii=False)}}
                             for c in turn.tool_calls]
    u = turn.usage
    prompt = u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()),
            "model": model, "choices": [{"index": 0, "message": msg,
                                         "finish_reason": _OPENAI_FINISH.get(turn.stop, "stop")}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": u.output_tokens,
                      "total_tokens": prompt + u.output_tokens}}


class OpenAIStream:
    """chat.completion.chunk events; tool calls are sent whole at the end."""

    def __init__(self, model: str):
        self.id, self.model, self.created = f"chatcmpl-{uuid.uuid4().hex[:24]}", model, int(time.time())

    def _chunk(self, delta: dict, finish: str | None = None, usage: dict | None = None) -> str:
        c: dict[str, Any] = {"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                             "model": self.model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage:
            c["usage"] = usage
        return f"data: {json.dumps(c, ensure_ascii=False)}\n\n"

    def start(self) -> str:
        return self._chunk({"role": "assistant", "content": ""})

    def text(self, t: str) -> str:
        return self._chunk({"content": t}) if t else ""

    def end(self, turn: Turn) -> str:
        out = ""
        for i, c in enumerate(turn.tool_calls):
            out += self._chunk({"tool_calls": [{"index": i, "id": c.id, "type": "function", "function": {
                "name": c.name, "arguments": json.dumps(c.input, ensure_ascii=False)}}]})
        usage = openai_response(turn, self.model)["usage"]
        return out + self._chunk({}, _OPENAI_FINISH.get(turn.stop, "stop"), usage) + "data: [DONE]\n\n"


# -- Anthropic Messages ---------------------------------------------------------------
def parse_anthropic(body: dict, cache: TurnCache) -> Request:
    texts: list[str] = []
    system = body.get("system")
    system_text = _text_of(system) if system else ""
    if system_text:
        texts.append(system_text)
    out: list[Message] = []
    for m in body.get("messages", []):
        content = m.get("content")
        blocks: list[dict[str, Any]] = ([{"type": "text", "text": content}] if isinstance(content, str)
                                        else (content or []))
        if m.get("role") == "assistant":
            text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            calls = [ToolCall(str(b.get("id", "")), str(b.get("name", "")),
                              b["input"] if isinstance(b.get("input"), dict) else {})
                     for b in blocks if b.get("type") == "tool_use"]
            texts += [text] + [json.dumps(c.input, ensure_ascii=False) for c in calls]
            out.append(cache.restore(AssistantMessage(text, calls)))
            continue
        results = [ToolResult(b.get("tool_use_id", ""), _text_of(b.get("content")), bool(b.get("is_error")))
                   for b in blocks if b.get("type") == "tool_result"]
        if results:
            texts += [r.content for r in results]
            _push_results(out, results)
        rest = [b for b in blocks if b.get("type") != "tool_result"]
        text, imgs = _text_of(rest), images_of(rest)
        if text or imgs:
            texts.append(text)
            out.append(UserMessage(text, images=imgs))
    tools = [schema_tool(t["name"], t.get("description", ""), t.get("input_schema"))
             for t in body.get("tools") or [] if "name" in t and "input_schema" in t]
    return Request(system_text, out, tools, bool(body.get("stream")), str(body.get("model", "")), texts)


_ANTHROPIC_STOP = {END: "end_turn", TOOL_USE: "tool_use", MAX_TOKENS: "max_tokens", REFUSAL: "refusal"}


def anthropic_response(turn: Turn, model: str) -> dict:
    content: list[dict] = [{"type": "text", "text": turn.text}] if turn.text else []
    content += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in turn.tool_calls]
    return {"id": f"msg_{uuid.uuid4().hex[:24]}", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": _ANTHROPIC_STOP.get(turn.stop, "end_turn"), "stop_sequence": None,
            "usage": {"input_tokens": turn.usage.input_tokens, "output_tokens": turn.usage.output_tokens,
                      "cache_read_input_tokens": turn.usage.cache_read_input_tokens}}


class AnthropicStream:
    """message_start, one text block streamed, tool_use blocks at the end,
    message_delta with the stop reason, message_stop."""

    def __init__(self, model: str):
        self.model, self.id = model, f"msg_{uuid.uuid4().hex[:24]}"
        self.block_open, self.index = False, 0

    @staticmethod
    def _ev(name: str, data: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def start(self) -> str:
        return self._ev("message_start", {"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})

    def text(self, t: str) -> str:
        if not t:
            return ""
        out = ""
        if not self.block_open:
            out += self._ev("content_block_start", {"type": "content_block_start", "index": self.index,
                                                    "content_block": {"type": "text", "text": ""}})
            self.block_open = True
        return out + self._ev("content_block_delta", {"type": "content_block_delta", "index": self.index,
                                                      "delta": {"type": "text_delta", "text": t}})

    def end(self, turn: Turn) -> str:
        out = ""
        if self.block_open:
            out += self._ev("content_block_stop", {"type": "content_block_stop", "index": self.index})
            self.index += 1
        for c in turn.tool_calls:
            out += self._ev("content_block_start", {"type": "content_block_start", "index": self.index,
                                                    "content_block": {"type": "tool_use", "id": c.id,
                                                                      "name": c.name, "input": {}}})
            out += self._ev("content_block_delta", {"type": "content_block_delta", "index": self.index, "delta": {
                "type": "input_json_delta", "partial_json": json.dumps(c.input, ensure_ascii=False)}})
            out += self._ev("content_block_stop", {"type": "content_block_stop", "index": self.index})
            self.index += 1
        out += self._ev("message_delta", {"type": "message_delta",
                                          "delta": {"stop_reason": _ANTHROPIC_STOP.get(turn.stop, "end_turn"),
                                                    "stop_sequence": None},
                                          "usage": {"output_tokens": turn.usage.output_tokens}})
        return out + self._ev("message_stop", {"type": "message_stop"})
