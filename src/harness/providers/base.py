"""The provider interface: one model endpoint the agent can talk to."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from harness.sensitivity import Level
from harness.tools.base import Tool
from harness.transcript import Message, Turn, Usage

# on_delta(kind, chunk): kind is "text" or "thinking".
DeltaCallback = Callable[[str, str], None]


class Provider(Protocol):
    id: str  # name from config, e.g. "claude" or "local"
    model: str
    # Highest data sensitivity this provider may receive.
    clearance: Level

    def complete(
        self,
        system: str,
        tools: list[Tool],
        transcript: list[Message],
        on_delta: DeltaCallback | None = None,
    ) -> Turn: ...

    def cost(self, usage: Usage) -> float | None:
        """USD for this usage, or None when unknown."""
        ...

    def count_tokens(self, system: str, tools: list[Tool], transcript: list[Message]) -> int | None:
        """Input tokens of the next request, or None when unsupported."""
        ...
