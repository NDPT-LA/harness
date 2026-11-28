"""Provider-neutral conversation history.

The agent keeps one transcript; each provider renders it into its own wire
format on every request. That is what lets a session move from a cloud model
to a local one mid-task when the data becomes too sensitive.

An assistant turn also keeps the provider's raw content (`raw`, `raw_provider`).
When the same provider renders it again, it sends the raw content back
unchanged - Claude's thinking and compaction blocks must round-trip intact.
Another provider renders only the neutral text and tool calls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from harness.sensitivity import Level


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]
    # Set when the provider could not parse the arguments as JSON.
    parse_error: str | None = None
    # Provider-specific fields that must be echoed back unchanged to the same
    # provider (e.g. Gemini's `extra_content.google.thought_signature`).
    extra: dict[str, Any] | None = None


@dataclass
class ToolResult:
    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class Image:
    media_type: str  # image/png, image/jpeg, image/gif, image/webp
    data: str  # base64
    source: str = ""  # where it came from (a path), for sensitivity rules and display


@dataclass
class UserMessage:
    text: str
    level: Level = Level.PUBLIC
    images: list[Image] = field(default_factory=list)


@dataclass
class AssistantMessage:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None
    raw_provider: str | None = None
    level: Level = Level.PUBLIC


@dataclass
class ToolResultsMessage:
    results: list[ToolResult]
    level: Level = Level.PUBLIC


@dataclass
class CompactionMessage:
    """Client-side compaction marker, appended (history stays append-only).

    When rendered, everything before `keep_from` is replaced by the original
    task plus `summary`; messages from `keep_from` on are sent as usual.
    """

    summary: str
    keep_from: int
    level: Level = Level.PUBLIC


Message = UserMessage | AssistantMessage | ToolResultsMessage | CompactionMessage


def effective_view(transcript: list[Message]) -> list[Message]:
    """What a provider should send: applies the latest compaction marker and
    merges consecutive user messages (some APIs reject them)."""
    idx = next((i for i in range(len(transcript) - 1, -1, -1)
                if isinstance(transcript[i], CompactionMessage)), None)
    if idx is None:
        msgs: list[Message] = list(transcript)
    else:
        c = transcript[idx]
        assert isinstance(c, CompactionMessage)
        first = next((m.text for m in transcript if isinstance(m, UserMessage)), "")
        head = UserMessage(f"{first}\n\n[The earlier part of this conversation was compacted. "
                           f"Summary of the work so far:]\n{c.summary}", c.level)
        msgs = [head, *(m for m in transcript[c.keep_from:idx] + transcript[idx + 1:]
                        if not isinstance(m, CompactionMessage))]
    merged: list[Message] = []
    for m in msgs:
        if isinstance(m, UserMessage) and merged and isinstance(merged[-1], UserMessage):
            prev = merged[-1]
            merged[-1] = UserMessage(prev.text + "\n\n" + m.text, max(prev.level, m.level), prev.images + m.images)
        else:
            merged.append(m)
    return merged


# -- serialization (sessions) ----------------------------------------------

def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {k: _jsonable(v) for k, v in vars(value).items()}
    return value


def message_to_dict(m: Message) -> dict[str, Any]:
    d = {k: _jsonable(v) for k, v in asdict(m).items()} if not isinstance(m, AssistantMessage) else {
        "text": m.text, "tool_calls": [asdict(c) for c in m.tool_calls], "raw": _jsonable(m.raw),
        "raw_provider": m.raw_provider}
    d["level"] = int(m.level)
    d["kind"] = type(m).__name__
    return d


def message_from_dict(d: dict[str, Any]) -> Message:
    d = dict(d)
    kind, level = d.pop("kind"), Level(d.pop("level", 0))
    if kind == "UserMessage":
        return UserMessage(d["text"], level, [Image(**i) for i in d.get("images", [])])
    if kind == "AssistantMessage":
        calls = [ToolCall(**c) for c in d.get("tool_calls", [])]
        return AssistantMessage(d["text"], calls, d.get("raw"), d.get("raw_provider"), level)
    if kind == "ToolResultsMessage":
        return ToolResultsMessage([ToolResult(**r) for r in d["results"]], level)
    if kind == "CompactionMessage":
        return CompactionMessage(d["summary"], d["keep_from"], level)
    raise ValueError(f"unknown message kind {kind!r}")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, other: Usage | None) -> None:
        if other is None:
            return
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens

    @property
    def total(self) -> int:
        return (self.input_tokens + self.output_tokens
                + self.cache_read_input_tokens + self.cache_creation_input_tokens)


# Neutral stop reasons every provider maps onto.
END = "end_turn"
TOOL_USE = "tool_use"
MAX_TOKENS = "max_tokens"
REFUSAL = "refusal"
PAUSE = "pause"  # server paused; resend to continue


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    stop: str
    usage: Usage
    raw: Any = None
