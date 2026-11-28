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

from dataclasses import dataclass, field
from typing import Any, Union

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
class UserMessage:
    text: str
    level: Level = Level.PUBLIC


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


Message = Union[UserMessage, AssistantMessage, ToolResultsMessage]


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, other: "Usage | None") -> None:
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
