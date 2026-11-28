"""Route each request to a provider cleared for the conversation's sensitivity,
and - among those - to the cheapest one that is good enough.

    level of conversation  ──▶  default provider, if its clearance >= level
                                else the first provider in `order` that is
                                else: blocked - nothing is sent anywhere

The check runs before *every* request, at the point data leaves the process.
Because the conversation level never decreases, a session that escalates
(say it read a .env file) stays on the cleared provider from then on.

Eligibility (data protection, always first):
    clearance >= level, or
    the provider redacts and clearance >= residual level (what masking cannot remove)

Choice among eligible providers:
    strategy = "preference"   default provider, then config order (as above)
    strategy = "cost"         cheapest provider whose `quality` >= the required
                              quality; quality is a 0..1 score, e.g. the
                              provider's eval pass rate. Unknown prices sort last.
The required quality can rise during a session (escalation): when the agent
gets stuck or its tool calls keep failing, the next request goes to a better
provider - like a cascade from a cheap model to a strong one.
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
    strategy: str = "preference"  # "preference" | "cost"
    min_quality: float = 0.0  # cost strategy: required quality at the start of a session
    escalate: bool = True  # raise the required quality when the agent struggles

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("Router needs at least one provider")
        ids = [p.id for p in self.providers]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate provider ids: {ids}")
        if self.default is not None and self.default not in ids:
            raise ValueError(f"default provider {self.default!r} not in {ids}")
        if self.strategy not in ("preference", "cost"):
            raise ValueError("routing strategy must be 'preference' or 'cost'")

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

    @staticmethod
    def cleared(p: Provider, level: Level, residual: Level) -> bool:
        if p.clearance >= level:
            return True
        return (bool(getattr(p, "redacts", False)) and p.clearance >= residual
                and level <= getattr(p, "redact_max", Level.CONFIDENTIAL))

    @staticmethod
    def quality(p: Provider) -> float:
        q = getattr(p, "quality", None)
        return float(q) if q is not None else 0.0

    @staticmethod
    def price(p: Provider) -> float:
        """Blended USD per 1M tokens (agents are input-heavy: ~90% input)."""
        prices = getattr(p, "prices", None)
        prices = prices() if callable(prices) else None
        if not prices:
            return float("inf")
        return 0.9 * prices[0] + 0.1 * prices[1]

    def select(self, level: Level, residual: Level | None = None, min_quality: float | None = None) -> Provider:
        residual = level if residual is None else residual
        eligible = [p for p in self.providers if self.cleared(p, level, residual)]
        if not eligible:
            raise NoProviderCleared(level, self.providers)
        if self.strategy == "preference":
            preferred = self.default_provider
            return preferred if preferred in eligible else eligible[0]
        need = self.min_quality if min_quality is None else min_quality
        good = [p for p in eligible if self.quality(p) >= need]
        if not good:  # nothing is good enough: take the best there is
            return max(eligible, key=self.quality)
        order = {p.id: i for i, p in enumerate(self.providers)}
        return min(good, key=lambda p: (self.price(p), -self.quality(p), order[p.id]))

    def better_than(self, p: Provider, level: Level, residual: Level) -> float | None:
        """The quality needed to move past `p`, or None if nothing cleared is better."""
        q = self.quality(p)
        better = [self.quality(x) for x in self.providers
                  if self.cleared(x, level, residual) and self.quality(x) > q]
        return min(better) if better else None
