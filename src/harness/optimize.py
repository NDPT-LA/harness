"""Automatic system-prompt optimisation against the eval suite.

    harness-eval optimize --provider local --proposer gemini --rounds 2 --candidates 2

The manual experiment (v1 vs v2 "run the tests") automated:
1. run the current prompt on the tuning tasks;
2. show a stronger model the prompt and what went wrong (task, grader's
   reasons, the agent's tool calls) and ask for K revised prompts;
3. run each candidate; keep the best (more passes; ties: fewer tokens);
4. repeat from the best; finally compare baseline and winner on the
   held-out tasks, which were never shown to the proposer.

Guards:
- the proposer only sees failures from trials whose sensitivity level it is
  cleared for (traces can contain whatever the agent read);
- a candidate must beat the incumbent to replace it, so noise does not
  ratchet the prompt around; with one trial per task, differences of one
  task are still noise - use --trials for decisions that matter;
- the held-out score is the one to believe.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.evals import TrialResult
from harness.sensitivity import Level
from harness.transcript import UserMessage

PROPOSER_SYSTEM = (
    "You improve the system prompt of a coding agent. You see the current prompt and the tasks the agent "
    "failed, with the grader's reasons and the agent's tool calls. Find the behaviour that caused the "
    "failures and write revised prompts that fix it without hurting other tasks. Keep prompts short and "
    "general: never mention specific tasks, files or answers (the agent is also tested on unseen tasks). "
    "Reply with a JSON array of strings, one complete system prompt per element, and nothing else."
)


@dataclass
class Score:
    passed: int
    total: int
    tokens: int

    def better_than(self, other: Score) -> bool:
        return (self.passed, -self.tokens) > (other.passed, -other.tokens)

    def __str__(self) -> str:
        return f"{self.passed}/{self.total}"


def score(results: list[TrialResult]) -> Score:
    return Score(sum(r.passed for r in results), len(results),
                 sum(r.input_tokens + r.output_tokens for r in results))


def tool_calls_of(trace: Path, limit: int = 25) -> list[str]:
    calls: list[str] = []
    if not trace.exists():
        return calls
    for line in trace.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "tool_call":
            args = json.dumps(e.get("input"), ensure_ascii=False)
            calls.append(f"{e.get('name')} {args[:160]}")
    return calls[:limit]


def failure_report(results: list[TrialResult], traces_dir: Path, prompts: dict[str, str],
                   clearance: Level) -> tuple[str, int]:
    """Text describing the failed trials the proposer may see; and how many were withheld."""
    parts, withheld = [], 0
    for r in results:
        if r.passed:
            continue
        try:
            lvl = Level.parse(r.level)
        except (ValueError, KeyError):
            lvl = Level.RESTRICTED
        if lvl > clearance:
            withheld += 1
            continue
        calls = tool_calls_of(traces_dir / f"{r.task}-{r.trial}.jsonl")
        parts.append(f"## Failed task\nPrompt: {prompts.get(r.task, '?')}\nGrader: {'; '.join(r.reasons)}\n"
                     f"Check output (end): {r.check_output[-600:]}\nAgent's final answer: {r.final_text[:500]}\n"
                     f"Agent's tool calls:\n" + "\n".join(f"  {c}" for c in calls))
    return "\n\n".join(parts), withheld


def parse_candidates(text: str, k: int) -> list[str]:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except ValueError:
        return []
    return [x.strip() for x in items if isinstance(x, str) and len(x.strip()) > 40][:k]


def propose(proposer: Any, system: str, report: str, k: int) -> list[str]:
    ask = (f"# Current system prompt\n{system}\n\n# Failures\n{report or '(none)'}\n\n"
           f"Write {k} revised system prompts as a JSON array of {k} strings.")
    turn = proposer.complete(PROPOSER_SYSTEM, [], [UserMessage(ask)], None)
    return parse_candidates(turn.text, k)


@dataclass
class Round:
    index: int
    incumbent: Score
    candidates: list[tuple[str, Score]] = field(default_factory=list)
    withheld: int = 0


@dataclass
class Outcome:
    baseline: str
    best: str
    baseline_score: Score
    best_score: Score
    rounds: list[Round]
    holdout: tuple[Score, Score] | None = None  # (baseline, best)


def optimize(system: str, evaluate: Callable[[str, str], tuple[list[TrialResult], Path]],
             proposer: Any, prompts: dict[str, str], rounds: int = 2, k: int = 2,
             evaluate_holdout: Callable[[str, str], list[TrialResult]] | None = None,
             on_event: Callable[[str], None] = print, out_dir: Path | None = None) -> Outcome:
    """`evaluate(system, label)` runs the tuning tasks and returns (results, traces dir)."""
    clearance = proposer.clearance
    base_results, traces = evaluate(system, "baseline")
    best, best_results = system, base_results
    best_score = base_score = score(base_results)
    on_event(f"baseline: {base_score}")
    history = []
    for i in range(1, rounds + 1):
        report, withheld = failure_report(best_results, traces, prompts, clearance)
        rnd = Round(i, best_score, withheld=withheld)
        history.append(rnd)
        if best_score.passed == best_score.total:
            on_event("every tuning task passes; stopping")
            break
        candidates = propose(proposer, best, report, k)
        if withheld:
            on_event(f"round {i}: {withheld} failure(s) withheld from the proposer (above its clearance)")
        if not candidates:
            on_event(f"round {i}: the proposer returned no usable prompt")
            break
        round_best = None
        for j, cand in enumerate(candidates, 1):
            if out_dir:
                (out_dir / f"round{i}-candidate{j}.txt").write_text(cand)
            res, tr = evaluate(cand, f"round {i} candidate {j}")
            s = score(res)
            rnd.candidates.append((cand, s))
            on_event(f"round {i} candidate {j}: {s} (incumbent {best_score})")
            if s.better_than(best_score) and (round_best is None or s.better_than(round_best[1])):
                round_best = (cand, s, res, tr)
        if round_best is None:
            on_event(f"round {i}: no candidate beat the incumbent; stopping")
            break
        best, best_score, best_results, traces = round_best
    outcome = Outcome(system, best, base_score, best_score, history)
    if evaluate_holdout and best != system:
        outcome.holdout = (score(evaluate_holdout(system, "holdout baseline")),
                           score(evaluate_holdout(best, "holdout best")))
        on_event(f"held-out: baseline {outcome.holdout[0]} -> best {outcome.holdout[1]}")
    if out_dir:
        (out_dir / "best.txt").write_text(best)
    return outcome
