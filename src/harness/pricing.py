"""Turn token usage into dollars, so every run shows what it cost.

Prices: USD per 1M tokens (Claude API first-party, Nov 2026). Cache writes cost
1.25x input (5-minute TTL), cache reads 0.1x input - except where a model
publishes its own cache-read price.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None  # None -> 0.1 x input

    @property
    def cache_read_rate(self) -> float:
        return self.cache_read if self.cache_read is not None else self.input * 0.1

    @property
    def cache_write_rate(self) -> float:
        return self.input * 1.25


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.0, 40.0, 0.20),
    "claude-opus-5-5": Price(4.0, 20.0, 0.20),
    "claude-sonnet-5-5": Price(2.0, 10.0, 0.10),
    "claude-haiku-5-5": Price(0.10, 0.50),
}


def cost_usd(model: str, usage) -> float | None:
    """`usage` is a harness Usage. Returns None for a model not in the table."""
    p = PRICES.get(model)
    return cost_from_price(p, usage) if p else None


def cost_from_price(p: Price, usage) -> float:
    return (
        usage.input_tokens * p.input
        + usage.output_tokens * p.output
        + usage.cache_read_input_tokens * p.cache_read_rate
        + usage.cache_creation_input_tokens * p.cache_write_rate
    ) / 1_000_000
