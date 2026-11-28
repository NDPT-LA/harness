"""Redaction: let a provider receive a conversation above its clearance, with
the sensitive values masked.

    "Email an.nguyen@gmail.com, phone 0912345678"
        -> sent:     "Email <EMAIL_1>, phone <VN_PHONE_1>"
        <- model:    write_file(content="Contact: <EMAIL_1>")
        -> executed: write_file(content="Contact: an.nguyen@gmail.com")

- Placeholders are stable for the whole session (the same value always maps
  to the same placeholder), so the model can still reason about identity
  ("<EMAIL_1> appears twice") and the request prefix - and the prompt cache -
  stays stable across turns.
- Replies are rehydrated before tools run and before the user sees them.
- Only what the detector *finds* can be masked. Sensitivity that comes from
  a file path, a session floor, a tool's declared level or a sub-agent report
  describes the whole source and cannot be masked away; the agent tracks it
  separately as the "residual" level, and the router only sends a redacted
  conversation to a provider cleared for that residual level.
"""

from __future__ import annotations

import copy
import re
import threading
from typing import Any

from harness.sensitivity import Detector, Level
from harness.transcript import (
    AssistantMessage,
    CompactionMessage,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    Turn,
    UserMessage,
)

_PLACEHOLDER = re.compile(r"<([A-Z_]+)_(\d+)>")


class Redactor:
    def __init__(self, detector: Detector | None = None):
        self.detector = detector or Detector()
        self._to_placeholder: dict[str, str] = {}
        self._to_value: dict[str, str] = {}
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _placeholder(self, value: str, rule: str) -> str:
        with self._lock:
            if value not in self._to_placeholder:
                tag = rule.upper()
                self._counts[tag] = self._counts.get(tag, 0) + 1
                ph = f"<{tag}_{self._counts[tag]}>"
                self._to_placeholder[value] = ph
                self._to_value[ph] = value
            return self._to_placeholder[value]

    def redact(self, text: str, keep_up_to: Level) -> str:
        """Mask every detected value above `keep_up_to`."""
        if not text:
            return text
        out, pos = [], 0
        for sp in self.detector.spans(text):
            if sp.level <= keep_up_to:
                continue
            out.append(text[pos:sp.start])
            out.append(self._placeholder(text[sp.start:sp.end], sp.rule))
            pos = sp.end
        out.append(text[pos:])
        return "".join(out)

    def rehydrate(self, text: str) -> str:
        if not text or "<" not in text:
            return text
        return _PLACEHOLDER.sub(lambda m: self._to_value.get(m.group(0), m.group(0)), text)

    def redact_any(self, value: Any, keep_up_to: Level) -> Any:
        if isinstance(value, str):
            return self.redact(value, keep_up_to)
        if isinstance(value, list):
            return [self.redact_any(v, keep_up_to) for v in value]
        if isinstance(value, dict):
            return {k: self.redact_any(v, keep_up_to) for k, v in value.items()}
        return value

    def rehydrate_any(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.rehydrate(value)
        if isinstance(value, list):
            return [self.rehydrate_any(v) for v in value]
        if isinstance(value, dict):
            return {k: self.rehydrate_any(v) for k, v in value.items()}
        return value

    @property
    def masked_count(self) -> int:
        return len(self._to_value)


class RedactingProvider:
    """Wraps a provider: masks what is above its clearance on the way out,
    restores the values on the way back. Everything else is delegated."""

    redacts = True

    def __init__(self, inner: Any, redactor: Redactor, max_level: Level = Level.CONFIDENTIAL):
        """`max_level`: the highest conversation level this provider may take in
        masked form. Default confidential: personal data is masked reliably, but
        credentials come in too many shapes for pattern matching, so restricted
        conversations stay off this provider unless you opt in."""
        self.inner = inner
        self.redactor = redactor
        self.redact_max = max_level

    def __getattr__(self, name: str) -> Any:  # id, model, clearance, cost, context_window ...
        return getattr(self.inner, name)

    def _redact_message(self, m: Message) -> Message:
        keep = self.inner.clearance
        r = self.redactor
        if isinstance(m, UserMessage):
            return UserMessage(r.redact(m.text, keep), m.level, m.images)  # images cannot be masked
        if isinstance(m, AssistantMessage):
            calls = [ToolCall(c.id, c.name, r.redact_any(c.input, keep), c.parse_error, c.extra) for c in m.tool_calls]
            # Raw provider content is only replayed to the provider that produced
            # it, which only ever saw redacted input - it holds placeholders already.
            return AssistantMessage(r.redact(m.text, keep), calls, m.raw, m.raw_provider, m.level)
        if isinstance(m, ToolResultsMessage):
            return ToolResultsMessage([ToolResult(x.tool_call_id, r.redact(x.content, keep), x.is_error)
                                       for x in m.results], m.level)
        if isinstance(m, CompactionMessage):
            return CompactionMessage(r.redact(m.summary, keep), m.keep_from, m.level)
        return m

    def complete(self, system: str, tools: list, transcript: list[Message], on_delta=None) -> Turn:
        keep = self.inner.clearance
        redacted = [self._redact_message(m) for m in transcript]
        turn = self.inner.complete(self.redactor.redact(system, keep), tools, redacted, on_delta)
        turn = copy.copy(turn)
        turn.text = self.redactor.rehydrate(turn.text)
        turn.tool_calls = [ToolCall(c.id, c.name, self.redactor.rehydrate_any(c.input), c.parse_error, c.extra)
                           for c in turn.tool_calls]
        return turn

    def request(self, system: str, tools: list, transcript: list[Message]) -> dict:
        """The request as it would be sent (masked), e.g. for a dry-run replay.
        Defined here so `__getattr__` cannot hand out the inner, unmasked one."""
        keep = self.inner.clearance
        return self.inner.request(self.redactor.redact(system, keep), tools,
                                  [self._redact_message(m) for m in transcript])

    def count_tokens(self, system: str, tools: list, transcript: list[Message]) -> int | None:
        keep = self.inner.clearance
        return self.inner.count_tokens(self.redactor.redact(system, keep), tools,
                                       [self._redact_message(m) for m in transcript])


class StreamRehydrator:
    """Rehydrate streamed text. A placeholder can be split across chunks
    ("...write to <EMA" + "IL_1> now"), so text that could still be the start
    of one is held back until it is complete or clearly is not one."""

    _PARTIAL = re.compile(r"<[A-Z_]*(?:_\d*)?$")

    def __init__(self, redactor: Redactor):
        self.redactor = redactor
        self.pending = ""

    def feed(self, chunk: str) -> str:
        text = self.pending + chunk
        m = self._PARTIAL.search(text)
        if m and len(text) - m.start() <= 40:
            self.pending, text = text[m.start():], text[:m.start()]
        else:
            self.pending = ""
        return self.redactor.rehydrate(text)

    def flush(self) -> str:
        text, self.pending = self.pending, ""
        return self.redactor.rehydrate(text)
