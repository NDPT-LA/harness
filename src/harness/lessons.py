"""Learning from failures: after a run that went wrong, write down one short
lesson; before the next task, hand the relevant lessons to the agent.

    book = LessonBook(".harness/lessons.jsonl")
    attach(agent, book)          # wraps agent.run
    agent.run("fix the failing test")
      -> [Lessons from earlier runs]
         - When a visible test passes but the spec lists more cases, test those cases too.

What counts as "went wrong" is only what the harness itself can see: the
run got stuck, ran out of turns or tokens, or a Stop gate (tests, review)
still refused after its retries. Hidden eval graders are deliberately not
used - a lesson learned from them would leak the answers into later runs.

Lessons are written by the model the conversation was already routed to,
from a compact summary of the run, and stored with that conversation's
sensitivity level. A lesson is only handed to a later conversation together
with its level: the conversation's level rises to it, so a lesson cannot
carry restricted details to a less-cleared provider.

Relevance is word overlap between the task and the lesson's task - crude
but local, and enough for a handful of lessons. Lessons go into the user
message, not the system prompt, so the prompt cache is unaffected.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from harness.agent import Agent, RunResult
from harness.sensitivity import Level
from harness.transcript import AssistantMessage, ToolResultsMessage, UserMessage

LESSON_SYSTEM = (
    "You review a failed run of a coding agent and write ONE lesson for next time: a single general "
    "sentence about how to work (what to check, what to do differently), useful for similar tasks. "
    "No file names, values or secrets from the run. If there is no general lesson, reply NONE."
)
BAD_STOPS = {"stuck", "max_turns", "max_tokens", "error"}
_WORD = re.compile(r"[a-zA-ZÀ-ỹ_]{3,}")


@dataclass
class Lesson:
    text: str
    task: str
    level: int
    when: float


class LessonBook:
    def __init__(self, path: str | Path = ".harness/lessons.jsonl", max_lessons: int = 200):
        self.path = Path(path)
        self.max = max_lessons
        self._lock = threading.Lock()

    def all(self) -> list[Lesson]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            try:
                out.append(Lesson(**json.loads(line)))
            except (ValueError, TypeError):
                continue
        return out[-self.max:]

    def add(self, lesson: Lesson) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(asdict(lesson), ensure_ascii=False) + "\n")
            self.path.chmod(0o600)

    def relevant(self, task: str, k: int = 3) -> list[Lesson]:
        words = {w.lower() for w in _WORD.findall(task)}
        scored = []
        for les in self.all():
            overlap = len(words & {w.lower() for w in _WORD.findall(les.task + " " + les.text)})
            if overlap >= 2:
                scored.append((overlap, les.when, les))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        seen, out = set(), []
        for _, _, les in scored:
            if les.text not in seen:
                seen.add(les.text)
                out.append(les)
            if len(out) == k:
                break
        return out


def went_wrong(r: RunResult) -> str:
    if r.stop_reason in BAD_STOPS:
        return f"the run ended with stop_reason={r.stop_reason}"
    if r.unresolved:
        return f"the checks still failed at the end: {r.unresolved[:800]}"
    return ""


def summarize_run(agent: Agent, task: str, r: RunResult, why: str, max_calls: int = 30) -> str:
    calls = []
    for m in agent.transcript:
        if isinstance(m, AssistantMessage):
            calls += [f"{c.name} {json.dumps(c.input, ensure_ascii=False)[:120]}" for c in m.tool_calls]
        elif isinstance(m, ToolResultsMessage):
            calls += [f"  -> error: {x.content[:120]}" for x in m.results if x.is_error]
    return (f"# Task\n{task[:1500]}\n\n# What went wrong\n{why}\n\n# Tool calls\n" +
            "\n".join(calls[-max_calls:]) + f"\n\n# Final answer\n{r.final_text[:800]}")


def reflect(agent: Agent, task: str, r: RunResult, why: str) -> str | None:
    provider = agent.router.select(agent.level, agent.residual)
    turn = provider.complete(LESSON_SYSTEM, [], [UserMessage(summarize_run(agent, task, r, why))], None)
    text = (turn.text or "").strip().strip('"').splitlines()[0].strip() if turn.text else ""
    if not text or text.upper().startswith("NONE") or len(text) > 400:
        return None
    return text


def attach(agent: Agent, book: LessonBook, k: int = 3, learn: bool = True) -> Agent:
    inner = agent.run

    def run(task: str, images: list | None = None) -> RunResult:
        hits = book.relevant(task, k)
        prompt = task
        if hits:
            lvl = Level(max(h.level for h in hits))
            if lvl > agent.level or lvl > agent.residual:
                agent.level, agent.residual = max(agent.level, lvl), max(agent.residual, lvl)
                if agent.session:
                    agent.session.level(agent.level, "lessons from earlier runs", agent.residual)
            prompt += "\n\n[Lessons from earlier runs]\n" + "\n".join(f"- {h.text}" for h in hits)
            agent.trace.log("lessons", used=[h.text for h in hits])
        r = inner(prompt, images)
        why = went_wrong(r) if learn else ""
        if why:
            try:
                text = reflect(agent, task, r, why)
            except Exception as exc:  # a failed reflection must not hide the run's result
                agent.trace.log("lesson_failed", error=f"{type(exc).__name__}: {exc}")
                text = None
            if text:
                book.add(Lesson(text, task[:500], int(max(agent.level, agent.residual)), time.time()))
                agent.trace.log("lesson", text=text)
        return r

    agent.run = run  # type: ignore[method-assign]
    return agent
