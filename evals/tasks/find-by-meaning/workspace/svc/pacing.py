import random


def next_gap(n: int, base: float = 0.5) -> float:
    """Seconds to sit idle before attempt n+1: grows each time, with jitter."""
    return base * (2 ** n) + random.random() / 10
