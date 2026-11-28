"""Route each request to a provider cleared for the conversation's sensitivity.

    level of conversation  ──▶  default provider, if its clearance >= level
                                else the first provider in `order` that is
                                else: blocked - nothing is sent anywhere

The check runs before *every* request, at the point data leaves the process.
Because the conversation level never decreases, a session that escalates
(say it read a .env file) stays on the cleared provider from then on.
"""

from __future__ import annotations

from dataclasses import dataclass

from harness.providers.base import Provider
from harness.sensitivity import Level


class NoProviderCleared(Exception):
    def __init__(self, level: Level, providers: list[Provider]):
        self.level = level
        cleared = ", ".join(f"{p.id}={p.clearance}" for p in providers) or "none"
        super().__init__(
            f"Conversation is {level}, but no configured provider is cleared for it "
            f"(clearances: {cleared}). Add a local provider with clearance >= {level}, "
            f"or start a new session."
        )


@dataclass
class Router:
    providers: list[Provider]
    default: str | None = None  # provider id; first provider if None

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("Router needs at least one provider")
        ids = [p.id for p in self.providers]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate provider ids: {ids}")
        if self.default is not None and self.default not in ids:
            raise ValueError(f"default provider {self.default!r} not in {ids}")

    @classmethod
    def single(cls, provider: Provider) -> "Router":
        return cls([provider])

    def get(self, provider_id: str) -> Provider:
        for p in self.providers:
            if p.id == provider_id:
                return p
        raise KeyError(provider_id)

    @property
    def default_provider(self) -> Provider:
        return self.get(self.default) if self.default else self.providers[0]

    def select(self, level: Level) -> Provider:
        preferred = self.default_provider
        if preferred.clearance >= level:
            return preferred
        for p in self.providers:
            if p.clearance >= level:
                return p
        raise NoProviderCleared(level, self.providers)
