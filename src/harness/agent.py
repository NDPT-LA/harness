"""The agent loop - provider-neutral.

    user task ──classify──▶ transcript (level = max so far)
       │
  ┌──▶ router.select(level) ──▶ provider.complete(system, tools, transcript)
  │       │ (no provider cleared → stop: "blocked", nothing is sent)
  │       ├─ end_turn    → done
  │       ├─ max_tokens  → stop; never run possibly-truncated tool calls
  │       ├─ refusal     → stop
  │       ├─ pause       → append, call again
  │       └─ tool_use    → approve + run every call → classify results
  └───────────────────────  → ALL results in ONE message

Invariants:
1. The transcript is append-only. Providers re-render it each request; an
   assistant turn keeps its raw provider content so it round-trips unchanged.
2. Every tool call gets exactly one result with the matching id, even when the
   tool failed or was denied.
3. Sensitivity only goes up. It is checked before every request, so data
   never reaches a provider whose clearance is below the conversation level.
4. The loop is bounded (`max_turns`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from harness.instructions import InstructionFile, render_instructions
from harness.providers.base import Provider
from harness.router import NoProviderCleared, Router
from harness.sensitivity import Detector, Level
from harness.tools.base import ToolContext, ToolRegistry
from harness.trace import Trace
from harness.transcript import (
    END, PAUSE, TOOL_USE,
    AssistantMessage, Message, ToolResult, ToolResultsMessage, Usage, UserMessage,
)

DEFAULT_SYSTEM = (
    "You are a careful software agent working inside a sandboxed workspace. "
    "Use the tools to inspect before you change anything. Keep changes minimal, "
    "verify your work (e.g. run the tests) and finish with a short summary of what you did. "
    "If a memory tool is available, view /memories when you start a task and save durable "
    "facts worth knowing next time (user preferences, project conventions, lessons from "
    "mistakes) - not transient task details."
)

# Approver: (tool_name, tool_input) -> True to allow, False to deny, or a
# string to deny with that reason (shown to the model).
Approver = Callable[[str, dict[str, Any]], "bool | str"]
# on_route(provider, level, reason): the provider changed for the next request.
RouteCallback = Callable[[Provider, Level, str], None]


def allow_all(_name: str, _input: dict[str, Any]) -> bool:
    return True


@dataclass
class AgentConfig:
    system: str = DEFAULT_SYSTEM
    max_turns: int = 30
    # Minimum sensitivity of the session (e.g. you know the repo is confidential).
    floor: Level = Level.PUBLIC
    # Stuck detection: the same tool call returning the same result this many
    # times in a row gets a warning; twice this many stops the run.
    stuck_threshold: int = 3


@dataclass
class RunResult:
    final_text: str
    stop_reason: str  # end_turn | max_tokens | refusal | max_turns | blocked | stuck
    turns: int
    usage: Usage
    cost_usd: float | None  # None if any provider's price is unknown
    level: Level
    providers_used: list[str] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        provider: Provider | Router,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        approver: Approver = allow_all,
        detector: Detector | None = None,
        trace: Trace | None = None,
        on_delta: Callable[[str, str], None] | None = None,
        on_tool: Callable[[str, dict[str, Any], str, bool], None] | None = None,
        on_route: RouteCallback | None = None,
        instructions: list[InstructionFile] | None = None,
    ):
        self.router = provider if isinstance(provider, Router) else Router.single(provider)
        self.tools = tools
        self.config = config or AgentConfig()
        self.approver = approver
        self.detector = detector or Detector()
        self.trace = trace or Trace(None)
        self.on_delta = on_delta
        self.on_tool = on_tool  # (name, input, result, is_error)
        self.on_route = on_route
        self.transcript: list[Message] = []
        self.level: Level = self.config.floor
        self._level_reason = f"session floor {self.config.floor}" if self.config.floor else "start"
        self._current: Provider | None = None
        self._repeats: list[str] = []  # signatures of recent (call, result) pairs
        # Project instructions become part of the (fixed) system prompt, and
        # are classified like any other input.
        self.system = self.config.system + render_instructions(instructions or [])
        for f in instructions or []:
            self._classify(f.text, str(f.path), 0, f"instructions {f.path.name}")

    # -- sensitivity -------------------------------------------------------
    def _classify(self, text: str, path: str | None, declared: int, source: str) -> Level:
        level, findings = self.detector.classify(text, path)
        level = max(level, Level(declared))
        if level > self.level:
            rules = ", ".join(f.rule for f in findings) or "declared by tool"
            reason = f"{source}: {rules}"
            self.trace.log("sensitivity", old=str(self.level), new=str(level), reason=reason)
            self.level, self._level_reason = level, reason
        return level

    def _select_provider(self) -> Provider:
        provider = self.router.select(self.level)
        if self._current is None or provider.id != self._current.id:
            self.trace.log("route", provider=provider.id, model=provider.model,
                           level=str(self.level), reason=self._level_reason)
            if self.on_route:
                self.on_route(provider, self.level, self._level_reason)
            self._current = provider
        return provider

    # -- tools -------------------------------------------------------------
    def _run_tools(self, calls: list[Any]) -> ToolResultsMessage:
        outcomes: dict[str, tuple[str, bool, int]] = {}
        approved = []
        # 1. Approvals, in order (they may prompt a human).
        for call in calls:
            self.trace.log("tool_call", name=call.name, input=call.input)
            if call.parse_error:
                outcomes[call.id] = (f"Could not parse tool arguments as JSON: {call.parse_error}", True, 0)
                continue
            tool = self.tools.get(call.name)
            verdict = self.approver(call.name, call.input) if tool and tool.requires_approval else True
            if verdict is True:
                approved.append(call)
            else:
                reason = verdict if isinstance(verdict, str) else (
                    "The user denied this tool call. Ask or try another approach.")
                outcomes[call.id] = (reason, True, 0)
                self.trace.log("denied", name=call.name, reason=reason)

        # 2. Execute: parallel-safe tools concurrently, others sequentially.
        ctx = ToolContext(level=int(self.level),
                          path_level=lambda p: int(self.detector.classify("", p)[0]))

        def execute(call: Any) -> None:
            out = self.tools.run(call.name, call.input, ctx)
            outcomes[call.id] = (out.content, out.is_error, out.level)

        parallel = [c for c in approved if getattr(self.tools.get(c.name), "parallel_safe", False)]
        for call in approved:
            if call not in parallel:
                execute(call)
        if len(parallel) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(parallel))) as pool:
                list(pool.map(execute, parallel))
        elif parallel:
            execute(parallel[0])

        # 3. Classify and collect, in the model's order.
        results, msg_level = [], Level.PUBLIC
        for call in calls:
            text, is_error, declared = outcomes[call.id]
            path = call.input.get("path") if isinstance(call.input, dict) else None
            path = path if isinstance(path, str) else None
            level = self._classify(text, path, declared, f"{call.name}({path or ''})")
            msg_level = max(msg_level, level)
            self.trace.log("tool_result", name=call.name, is_error=is_error, level=str(level), content=text)
            if self.on_tool:
                self.on_tool(call.name, call.input, text, is_error)
            text += self._stuck_note(call, text)
            results.append(ToolResult(call.id, text, is_error))
        return ToolResultsMessage(results, msg_level)

    def _stuck_note(self, call: Any, result: str) -> str:
        """Detect the agent repeating the exact same call and getting the same result."""
        import hashlib
        import json as _json

        sig = hashlib.sha256(_json.dumps([call.name, call.input, result], sort_keys=True,
                                         default=str).encode()).hexdigest()
        self._repeats = (self._repeats + [sig])[-(2 * self.config.stuck_threshold):]
        streak = 0
        for s in reversed(self._repeats):
            if s != sig:
                break
            streak += 1
        if streak >= self.config.stuck_threshold:
            self.trace.log("stuck_warning", name=call.name, repeats=streak)
            return (f"\n\n[harness] You have made this exact call {streak} times and got the same result. "
                    "Repeating it will not help: change your approach, or stop and explain what is blocking you.")
        return ""

    @property
    def stuck(self) -> bool:
        n = 2 * self.config.stuck_threshold
        return len(self._repeats) >= n and len(set(self._repeats[-n:])) == 1

    # -- the loop ----------------------------------------------------------
    def run(self, task: str) -> RunResult:
        """Run one user task to completion. Call again to continue the conversation."""
        level = self._classify(task, None, 0, "user task")
        self.transcript.append(UserMessage(task, level))
        self.trace.log("user", content=task, level=str(level))
        usage, cost, cost_known, used = Usage(), 0.0, True, []
        last_text, turns = "", 0

        def result(stop: str) -> RunResult:
            return RunResult(last_text, stop, turns, usage, cost if cost_known else None, self.level, used)

        while turns < self.config.max_turns:
            try:
                provider = self._select_provider()
            except NoProviderCleared as exc:
                self.trace.log("blocked", level=str(self.level), reason=str(exc))
                last_text = str(exc)
                return result("blocked")
            turns += 1
            if provider.id not in used:
                used.append(provider.id)

            tools = list(self.tools.tools.values())
            turn = provider.complete(self.system, tools, self.transcript, self.on_delta)
            usage.add(turn.usage)
            c = provider.cost(turn.usage)
            if c is None:
                cost_known = False
            else:
                cost += c
            self.transcript.append(AssistantMessage(turn.text, turn.tool_calls, turn.raw, provider.id, self.level))
            self.trace.log("assistant", provider=provider.id, stop=turn.stop, text=turn.text)
            if turn.text:
                last_text = turn.text

            if turn.stop == TOOL_USE and turn.tool_calls:
                self.transcript.append(self._run_tools(turn.tool_calls))
                if self.stuck:
                    self.trace.log("stuck", turns=turns)
                    return result("stuck")
                continue
            if turn.stop == PAUSE:
                continue
            # end_turn / max_tokens / refusal: the turn is over. Tool calls cut
            # off by max_tokens or a refusal are never run - but each still
            # needs a result so the history stays valid.
            if turn.tool_calls:
                self.transcript.append(ToolResultsMessage([
                    ToolResult(c.id, f"Not executed: turn ended with stop_reason={turn.stop}.", True)
                    for c in turn.tool_calls
                ]))
            return result(turn.stop if turn.stop != TOOL_USE else END)

        self.trace.log("max_turns_reached", turns=turns)
        return result("max_turns")

    def count_context_tokens(self) -> int | None:
        provider = self.router.select(self.level)
        return provider.count_tokens(self.system, list(self.tools.tools.values()), self.transcript)
