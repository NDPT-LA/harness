"""Statistics for small eval suites: how sure can we be?

With 15-25 tasks and a few trials each, a difference of one or two passes
is often noise. Three tools, all plain Python:

- wilson(k, n): a 95% confidence interval for a pass rate. Better than
  p +- 1.96*sqrt(p(1-p)/n) at small n and near 0% or 100%.
- paired_bootstrap(a, b): the change in mean pass rate between two runs,
  resampling *tasks* (the unit that varies most), with a 95% interval. If
  the interval contains 0, the runs are not distinguishable.
- sign_test(a, b): of the tasks whose pass rate changed, how many got
  better vs worse; the exact two-sided binomial p-value of that split.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping

Z95 = 1.959964


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap(a: Mapping[str, float], b: Mapping[str, float], iters: int = 10_000,
                     seed: int = 0) -> tuple[float, float, float]:
    """(observed delta, low, high) of mean(b) - mean(a) over the shared tasks."""
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return 0.0, 0.0, 0.0
    diffs = [b[t] - a[t] for t in tasks]
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(iters))
    return observed, means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def sign_test(a: Mapping[str, float], b: Mapping[str, float]) -> tuple[int, int, float]:
    """(tasks better, tasks worse, two-sided p-value)."""
    tasks = set(a) & set(b)
    better = sum(b[t] > a[t] for t in tasks)
    worse = sum(b[t] < a[t] for t in tasks)
    n, k = better + worse, min(better, worse)
    if n == 0:
        return 0, 0, 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return better, worse, min(1.0, 2 * tail)
