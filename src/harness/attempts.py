"""Best of N: run the same task several times in separate copies of the
workspace, keep the first copy whose checks pass.

    result = best_of(3, make_agent, "fix the failing test", Path("repo"),
                     check="python -m pytest -q")

Small models are often *able* to solve a task but not reliably (pass@3 high,
pass^3 low). When a check can tell a good result from a bad one, spending
more attempts turns "sometimes" into "usually". Each attempt is an
independent conversation in its own copy, so a bad attempt leaves no trace
in the real workspace; only the chosen copy is synced back.

If no attempt passes, the one with the fewest failing tests is kept (or
none, with keep_failed=False). Attempts run one after another: a local
model on one GPU gains nothing from running them in parallel, and stopping
at the first pass saves the rest.
"""

from __future__ import annotations

import filecmp
import re
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.agent import Agent, RunResult
from harness.tools.builtin import ShellRunner
from harness.verify import run_check

# Not copied into attempts, and never touched when syncing back.
IGNORE = {".git", ".harness", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache"}


@dataclass
class Attempt:
    index: int
    result: RunResult | None
    exit_code: int | None  # of the check; None if there was no check
    check_output: str = ""
    error: str = ""
    passed: bool = False
    failures: int = 0  # failing tests, for choosing among failed attempts


@dataclass
class BestOf:
    chosen: Attempt | None
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.chosen and self.chosen.passed)


def _failures(code: int, output: str) -> int:
    if code == 0:
        return 0
    n = sum(int(m) for m in re.findall(r"(\d+) (?:failed|errors?)\b", output))
    return n or 10_000  # failed without a count (crash, syntax error): worst


def _ignore(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in IGNORE}


def sync_back(src: Path, dst: Path) -> list[str]:
    """Make `dst` match `src` (except IGNORE dirs); return changed paths."""
    changed = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if set(rel.parts) & IGNORE or p.is_dir():
            continue
        target = dst / rel
        if not target.exists() or not filecmp.cmp(p, target, shallow=False):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            changed.append(str(rel))
    for p in sorted(dst.rglob("*"), reverse=True):
        rel = p.relative_to(dst)
        if set(rel.parts) & IGNORE:
            continue
        if not (src / rel).exists():
            if p.is_dir():
                if not any(p.iterdir()):
                    p.rmdir()
            else:
                p.unlink()
                changed.append(str(rel))
    return changed


def best_of(n: int, make_agent: Callable[[Path, int], Agent], task: str, root: Path,
            check: str | None = None, shell: ShellRunner | None = None, ok_exit_codes: tuple[int, ...] = (0, 5),
            timeout: int = 300, keep_failed: bool = True,
            on_attempt: Callable[[Attempt], None] | None = None) -> BestOf:
    """`make_agent(workspace, index)` builds a fresh agent for one attempt."""
    if n < 1:
        raise ValueError("n must be >= 1")
    root = Path(root)
    out = BestOf(None)
    best: tuple[int, Path] | None = None  # (failures, copy) of the best failed attempt
    with tempfile.TemporaryDirectory(prefix="harness-attempts-") as tmp:
        for i in range(1, n + 1):
            ws = Path(tmp) / f"attempt-{i}"
            shutil.copytree(root, ws, ignore=_ignore)
            a = Attempt(i, None, None)
            try:
                a.result = make_agent(ws, i).run(task)
            except Exception as exc:  # one broken attempt must not end the others
                a.error = f"{type(exc).__name__}: {exc}"
            if check and not a.error:
                a.exit_code, a.check_output = run_check(check, ws, shell, timeout)
                a.passed = a.exit_code in ok_exit_codes
                a.failures = 0 if a.passed else _failures(a.exit_code, a.check_output)
            elif not check:
                a.passed = not a.error and a.result is not None and a.result.stop_reason == "end_turn"
            out.attempts.append(a)
            if on_attempt:
                on_attempt(a)
            if a.passed:
                sync_back(ws, root)
                out.chosen = a
                return out
            if not a.error and (best is None or a.failures < best[0]):
                best = (a.failures, ws)
                out.chosen = a
        if keep_failed and best is not None:
            sync_back(best[1], root)
        elif not keep_failed:
            out.chosen = None
    return out


def merged_usage(attempts: list[Attempt]) -> dict[str, Any]:
    """Totals over every attempt (what best-of really cost)."""
    turns = sum(a.result.turns for a in attempts if a.result)
    inp = sum(a.result.usage.input_tokens + a.result.usage.cache_read_input_tokens for a in attempts if a.result)
    outp = sum(a.result.usage.output_tokens for a in attempts if a.result)
    costs = [a.result.cost_usd for a in attempts if a.result]
    known = [c for c in costs if c is not None]
    cost = sum(known) if costs and len(known) == len(costs) else None
    return {"turns": turns, "input_tokens": inp, "output_tokens": outp, "cost_usd": cost}
