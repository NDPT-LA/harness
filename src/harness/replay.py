"""Replay one turn of a saved session against another model or prompt.

    harness-eval replay last --turn 3 --provider local
    harness-eval replay 20261128-1612-ab12 --turn 5 --system evals/prompts/v2-verify.txt
    harness-eval replay last --turn 3 --dry          # show the request, call nothing

The session log holds the exact transcript, so "what would model B have done
at the point where model A went wrong?" costs one request instead of a whole
new run - and the answer is not muddied by B's own earlier choices. Nothing
is executed: the new reply's tool calls are only printed.

The session's (highest) sensitivity level still applies: a provider that
was not cleared for the conversation is refused, exactly as the router would.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from harness.router import Router
from harness.sessions import SessionData
from harness.transcript import AssistantMessage, Message, Turn


@dataclass
class ReplayPoint:
    index: int  # position of the original assistant message in the transcript
    prefix: list[Message]
    original: AssistantMessage


def assistant_turns(transcript: list[Message]) -> list[int]:
    return [i for i, m in enumerate(transcript) if isinstance(m, AssistantMessage)]


def point(data: SessionData, turn: int) -> ReplayPoint:
    """`turn` is 1-based over the session's assistant messages."""
    turns = assistant_turns(data.transcript)
    if not 1 <= turn <= len(turns):
        raise ValueError(f"turn must be 1..{len(turns)} for this session")
    i = turns[turn - 1]
    original = data.transcript[i]
    assert isinstance(original, AssistantMessage)
    return ReplayPoint(i, data.transcript[:i], original)


def pick_provider(router: Router, data: SessionData, provider_id: str | None) -> Any:
    level, residual = data.level, data.residual
    if provider_id:
        p = router.get(provider_id)
        if not Router.cleared(p, level, residual):
            raise PermissionError(f"{p.id} (clearance {p.clearance}) is not cleared for this session "
                                  f"(level {level}): replaying would send it data above its clearance")
        return p
    return router.select(level, residual)


def describe(text: str, calls: list[Any]) -> str:
    out = [text.strip()] if text and text.strip() else []
    for c in calls:
        args = json.dumps(c.input, ensure_ascii=False)
        out.append(f"-> {c.name} {args if len(args) <= 300 else args[:297] + '...'}")
    return "\n".join(out) or "(empty)"


def replay(provider: Any, system: str, tools: list[Any], p: ReplayPoint) -> Turn:
    return provider.complete(system, tools, p.prefix, None)

