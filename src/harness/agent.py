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

import contextvars
import copy
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from harness import telemetry
from harness.hooks import HookManager
from harness.instructions import InstructionFile, render_instructions
from harness.providers.base import Provider
from harness.router import NoProviderCleared, Router
from harness.sensitivity import Detector, Level
from harness.tools.base import Tool, ToolContext, ToolRegistry
from harness.trace import Trace
from harness.transcript import (
    END,
    PAUSE,
    TOOL_USE,
    AssistantMessage,
    CompactionMessage,
    Image,
    Message,
    ToolResult,
    ToolResultsMessage,
    Usage,
    UserMessage,
)

if False:  # typing only
    from harness.sessions import SessionData, SessionWriter

SUMMARY_PROMPT = (
    "Your context window is nearly full, so the conversation so far will be replaced by a summary. "
    "Do not call any tools. Write a summary that lets you continue the task without the earlier "
    "messages: the user's goal and constraints, what you have done (files read or changed, commands "
    "run and their outcomes), key facts and decisions, errors to avoid repeating, and the exact next "
    "steps. Be specific (paths, names, values) and concise."
)

DEFAULT_SYSTEM = (
    "You are a careful software agent working inside a sandboxed workspace. "
    "Use the tools to inspect before you change anything. Keep changes minimal, "
    "verify your work (e.g. run the tests) and finish with a short summary of what you did. "
    "If a memory tool is available, view /memories when you start a task and save durable "
    "facts worth knowing next time (user preferences, project conventions, lessons from "
    "mistakes) - not transient task details."
)

RISKS = ("low", "medium", "high")
RISK_PROPERTY = {
    "type": "string",
    "enum": list(RISKS),
    "description": ("Your honest assessment of this call's risk. low: read-only or trivially reversible "
                    "(e.g. running tests, editing a file you just created). medium: changes the project in a "
                    "way that is reversible (editing source files, installing a dev dependency). high: "
                    "destructive, irreversible or outside the project (deleting files, force-pushing, "
                    "network uploads, touching credentials, system changes)."),
}

# Approver: (tool_name, tool_input) -> True to allow, False to deny, or a
# string to deny with that reason (shown to the model). With
# AgentConfig.risk_assessment it is also passed risk="low|medium|high|unknown".
Approver = Callable[[str, dict[str, Any]], "bool | str"]
# on_route(provider, level, reason): the provider changed for the next request.
RouteCallback = Callable[[Provider, Level, str], None]


def allow_all(_name: str, _input: dict[str, Any], **_: Any) -> bool:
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
    # Client-side compaction for providers without a server-side one: compact
    # when the last request used more than this share of the provider's
    # context window (providers expose `context_window`; None disables).
    compact_ratio: float = 0.8
    # Cost routing: escalate to a better provider after this many failed tool
    # calls in a row (or when stuck detection fires).
    escalate_after_errors: int = 3
    # A Stop hook may block the agent from finishing (e.g. the tests fail);
    # its reason goes back to the model, at most this many times per task.
    max_stop_blocks: int = 2
    # Ask the model to rate each call that needs approval (security_risk);
    # the permission policy can then auto-allow low-risk calls.
    risk_assessment: bool = False
    # Tool results longer than this many characters keep only head + tail in
    # the context; the rest is stored and read with read_output (None: off).
    offload_chars: int | None = None
    # Images are opaque to the detector: treat each as at least this sensitive.
    image_level: Level = Level.INTERNAL


@dataclass
class RunResult:
    final_text: str
    stop_reason: str  # end_turn | max_tokens | refusal | max_turns | blocked | stuck | blocked_by_hook | interrupted
    turns: int
    usage: Usage
    cost_usd: float | None  # None if any provider's price is unknown
    level: Level
    providers_used: list[str] = field(default_factory=list)
    # A Stop gate still refused when its retries ran out (e.g. tests still fail).
    unresolved: str = ""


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
        session: SessionWriter | None = None,
        hooks: HookManager | None = None,
    ):
        self.router = provider if isinstance(provider, Router) else Router.single(provider)
        self.tools = tools
        self.outputs = None
        if config and config.offload_chars:
            from harness.offload import OutputStore, read_output_tool

            self.outputs = OutputStore(config.offload_chars)
            tools.tools["read_output"] = read_output_tool(self.outputs)  # bound to this agent's store
        self.config = config or AgentConfig()
        self.approver = approver
        import inspect

        try:
            params = inspect.signature(approver).parameters
            self._approver_takes_taint = "tainted" in params or any(
                p.kind is p.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            self._approver_takes_taint = False
        # Taint: the first untrusted content the conversation took in (a file,
        # a command's output, an MCP result). Never cleared within a session:
        # injected instructions may act many turns later.
        self.tainted_by: str | None = None
        # cancel() from another thread (a TUI's Esc, an editor's session/cancel)
        self._cancel = threading.Event()
        self.detector = detector or Detector()
        self.trace = trace or Trace(None)
        self.on_delta = on_delta
        self.on_tool = on_tool  # (name, input, result, is_error)
        self.on_route = on_route
        self.transcript: list[Message] = []
        self.level: Level = self.config.floor
        # What masking cannot remove (paths, floors, declared levels): a
        # redacting provider only needs clearance for this.
        self.residual: Level = self.config.floor
        self._level_reason = f"session floor {self.config.floor}" if self.config.floor else "start"
        self._current: Provider | None = None
        # Cost routing: the quality the next provider must have. Rises when the
        # agent struggles (escalation); never falls within a session.
        self.required_quality: float = self.router.min_quality
        self._escalate_reason = ""
        self._consecutive_tool_errors = 0
        self._repeats: list[str] = []  # signatures of recent (call, result) pairs
        self.session = session
        self.hooks = hooks or HookManager()
        self._last_prompt_tokens = 0
        # Notes for the model about things that happened outside the loop
        # (e.g. the user restored a checkpoint); sent with the next task.
        self.pending_notes: list[str] = []
        self._files_changed: list[str] = []  # edited/written by tools during the current task
        self._risk_seen: dict[str, str] = {}
        # Project instructions become part of the (fixed) system prompt, and
        # are classified like any other input.
        self.system = self.config.system + render_instructions(instructions or [])
        for f in instructions or []:
            self._classify(f.text, str(f.path), 0, f"instructions {f.path.name}")

    # -- sensitivity -------------------------------------------------------
    def _classify(self, text: str, path: str | None, declared: int, source: str) -> Level:
        level, residual, findings = self.detector.classify_split(text, path)
        level = max(level, Level(declared))
        residual = max(residual, Level(declared))  # a declared level cannot be masked
        if level > self.level or residual > self.residual:
            rules = ", ".join(f.rule for f in findings) or "declared by tool"
            reason = f"{source}: {rules}"
            if level > self.level:
                self.trace.log("sensitivity", old=str(self.level), new=str(level), reason=reason)
                self.level, self._level_reason = level, reason
            self.residual = max(self.residual, residual)
            if self.session:
                self.session.level(self.level, reason, self.residual)
        return level

    # -- transcript --------------------------------------------------------
    def _append(self, m: Message) -> None:
        """The single place history grows: memory and, if set, the session log."""
        self.transcript.append(m)
        if self.session:
            self.session.message(m)

    def restore(self, data: SessionData) -> None:
        """Continue a saved session: its transcript and its (never lower) level."""
        self.transcript = list(data.transcript)
        if data.level > self.level:
            self.level, self._level_reason = data.level, f"resumed session: {data.level_reason}"
        self.residual = max(self.residual, data.residual)
        if any(isinstance(m, ToolResultsMessage) for m in self.transcript):
            self.tainted_by = self.tainted_by or "resumed session"

    # -- compaction ----------------------------------------------------------
    def _maybe_compact(self, provider: Provider) -> Usage | None:
        window = getattr(provider, "context_window", None)
        if not window or getattr(provider, "server_compaction", False):
            return None
        if self._last_prompt_tokens < window * self.config.compact_ratio:
            return None
        # Keep the tail the next request needs intact: the last assistant turn
        # with its tool results, or the newest user message.
        keep_from = len(self.transcript) - 1
        if isinstance(self.transcript[-1], ToolResultsMessage) and keep_from > 0:
            keep_from -= 1
        probe = [*self.transcript, UserMessage(SUMMARY_PROMPT)]
        tools = self._provider_tools()
        turn = provider.complete(self.system, tools, probe, None)
        summary = turn.text.strip()
        if not summary:
            self.trace.log("compaction_failed", provider=provider.id, stop=turn.stop)
            return turn.usage
        # The summary is derived from everything so far: it inherits the level.
        self._append(CompactionMessage(summary, keep_from, self.level))
        self.trace.log("compaction", provider=provider.id, before_tokens=self._last_prompt_tokens,
                       summary_chars=len(summary))
        if self.on_route:  # reuse the status channel the CLI already prints
            self.on_route(provider, self.level, f"context compacted ({self._last_prompt_tokens:,} tokens)")
        self._last_prompt_tokens = 0
        return turn.usage

    def _select_provider(self) -> Provider:
        provider = self.router.select(self.level, self.residual, self.required_quality)
        if self._current is None or provider.id != self._current.id:
            reason = self._escalate_reason or self._level_reason
            if provider.clearance < self.level:
                reason += f" (redacted: values above {provider.clearance} are masked)"
            self.trace.log("route", provider=provider.id, model=provider.model, level=str(self.level),
                           residual=str(self.residual), quality=self.required_quality, reason=reason)
            if self.on_route:
                self.on_route(provider, self.level, reason)
            self._current = provider
            self._escalate_reason = ""
        return provider

    def _maybe_escalate(self, why: str) -> None:
        """Cost routing cascade: the current provider is struggling, so require
        a better one from the next request on (if a better one is cleared)."""
        if self.router.strategy != "cost" or not self.router.escalate or self._current is None:
            return
        need = self.router.better_than(self._current, self.level, self.residual)
        if need is not None and need > self.required_quality:
            self.trace.log("escalate", from_provider=self._current.id, why=why, required_quality=need)
            self.required_quality = need
            self._escalate_reason = f"escalated: {why}"

    # -- tools -------------------------------------------------------------
    # -- risk self-assessment (OpenHands-style) ---------------------------------
    def _provider_tools(self) -> list[Tool]:
        """The tools as the model sees them. With risk assessment on, every tool
        that needs approval gets a required `security_risk` argument: the model
        rates its own call in the same request, at no extra cost."""
        tools = list(self.tools.tools.values())
        if not self.config.risk_assessment:
            return tools
        out = []
        for t in tools:
            if not t.requires_approval or t.native_definition is not None:
                out.append(t)
                continue
            schema = copy.deepcopy(t.definition()["input_schema"])
            schema.setdefault("properties", {})["security_risk"] = RISK_PROPERTY
            schema["required"] = [*schema.get("required", []), "security_risk"]
            out.append(replace(t, json_schema=schema))
        return out

    def _split_risk(self, call: Any) -> tuple[dict[str, Any], str | None]:
        """Tool arguments without `security_risk` (never mutating the call in the
        transcript), and the model's risk rating if it gave a valid one.

        Ratings are sticky per (tool, arguments): models re-try a denied call with
        a lower rating, so the highest rating ever given for the same call wins."""
        if not isinstance(call.input, dict) or "security_risk" not in call.input:
            return call.input, None
        args = {k: v for k, v in call.input.items() if k != "security_risk"}
        risk = str(call.input["security_risk"]).lower()
        if risk not in RISKS:
            return args, None
        key = json.dumps([call.name, args], sort_keys=True, default=str)
        prev = self._risk_seen.get(key)
        if prev is not None and RISKS.index(prev) > RISKS.index(risk):
            self.trace.log("risk_downgrade_ignored", name=call.name, claimed=risk, kept=prev)
            risk = prev
        self._risk_seen[key] = risk
        return args, risk

    # -- tools -------------------------------------------------------------
    def _run_tools(self, calls: list[Any]) -> ToolResultsMessage:
        outcomes: dict[str, tuple[str, bool, int]] = {}
        approved = []
        args_of: dict[str, Any] = {}
        # 1. Approvals, in order (they may prompt a human).
        for call in calls:
            args, risk = self._split_risk(call)
            args_of[call.id] = args
            self.trace.log("tool_call", name=call.name, input=args, risk=risk)
            if call.parse_error:
                outcomes[call.id] = (f"Could not parse tool arguments as JSON: {call.parse_error}", True, 0)
                continue
            tool = self.tools.get(call.name)
            if tool and tool.requires_approval:
                kw: dict[str, Any] = {}
                if self.config.risk_assessment:
                    kw["risk"] = risk or "unknown"
                if self._approver_takes_taint:
                    kw["tainted"] = self.tainted_by
                verdict = self.approver(call.name, args, **kw)
            else:
                verdict = True
            if verdict is True:
                pre = self.hooks.fire("PreToolUse", tool_name=call.name, tool_input=args)
                if pre.block:
                    outcomes[call.id] = (f"Blocked by a PreToolUse hook: {pre.reason}", True, 0)
                    self.trace.log("hook_blocked", name=call.name, reason=pre.reason)
                else:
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
            with telemetry.span(f"execute_tool {call.name}", {
                    "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": call.name,
                    "gen_ai.tool.call.id": call.id}) as sp:
                out = self.tools.run(call.name, args_of[call.id], ctx)
                sp.set_attribute("harness.tool.is_error", out.is_error)
            outcomes[call.id] = (out.content, out.is_error, out.level)

        parallel = [c for c in approved if getattr(self.tools.get(c.name), "parallel_safe", False)]
        for call in approved:
            if call not in parallel:
                execute(call)
        if len(parallel) > 1:
            # Each worker runs in a copy of this context, so its span nests under the agent's.
            contexts = {c.id: contextvars.copy_context() for c in parallel}
            pool = ThreadPoolExecutor(max_workers=min(8, len(parallel)))
            try:
                list(pool.map(lambda c: contexts[c.id].run(execute, c), parallel))
            except BaseException:  # Ctrl-C: stop the workers' commands instead of waiting for them
                from harness.tools.builtin import kill_running

                kill_running()
                raise
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        elif parallel:
            execute(parallel[0])

        # 3. Classify and collect, in the model's order.
        results, msg_level = [], Level.PUBLIC
        approved_ids = {c.id for c in approved}
        for call in calls:
            args = args_of[call.id]
            text, is_error, declared = outcomes[call.id]
            if call.id in approved_ids:
                post = self.hooks.fire("PostToolUse", tool_name=call.name, tool_input=args,
                                       tool_result=text, is_error=is_error)
                extra = "\n".join(x for x in (post.reason, post.context) if x)
                if extra:
                    text += f"\n\n[hook output]\n{extra}"
            path = args.get("path") if isinstance(args, dict) else None
            path = path if isinstance(path, str) else None
            level = self._classify(text, path, declared, f"{call.name}({path or ''})")
            msg_level = max(msg_level, level)
            self.trace.log("tool_result", name=call.name, is_error=is_error, level=str(level), content=text)
            if self.on_tool:
                self.on_tool(call.name, args, text, is_error)
            if call.id in approved_ids and not self.tainted_by:
                t = self.tools.get(call.name)
                if not (t and t.trusted_output):
                    self.tainted_by = f"{call.name}({path or ''})"
                    self.trace.log("tainted", source=self.tainted_by)
            if self.outputs is not None and call.name != "read_output":
                text = self.outputs.offload(text, level)
            text += self._stuck_note(call, text)
            self._consecutive_tool_errors = self._consecutive_tool_errors + 1 if is_error else 0
            if self._consecutive_tool_errors >= self.config.escalate_after_errors:
                self._maybe_escalate(f"{self._consecutive_tool_errors} failed tool calls in a row")
            if call.id in approved_ids and not is_error:
                changed = [path] if call.name in ("edit_file", "write_file") and path else []
                if call.name in ("apply_changes", "apply_patch") and ": " in text:  # "Patched: a.py, b.py"
                    changed = text.split(": ", 1)[1].splitlines()[0].split(", ")
                self._files_changed += [p for p in changed if p not in self._files_changed]
            results.append(ToolResult(call.id, text, is_error))
        return ToolResultsMessage(results, msg_level)

    def _stuck_note(self, call: Any, result: str) -> str:
        """Detect the agent repeating the exact same call and getting the same result."""
        import hashlib
        import json as _json

        sig = hashlib.sha256(_json.dumps([call.name, call.input, result], sort_keys=True,
                                         default=str).encode()).hexdigest()
        self._repeats = ([*self._repeats, sig])[-(2 * self.config.stuck_threshold):]
        streak = 0
        for s in reversed(self._repeats):
            if s != sig:
                break
            streak += 1
        if streak >= self.config.stuck_threshold:
            self.trace.log("stuck_warning", name=call.name, repeats=streak)
            self._maybe_escalate(f"repeated {call.name} call")
            return (f"\n\n[harness] You have made this exact call {streak} times and got the same result. "
                    "Repeating it will not help: change your approach, or stop and explain what is blocking you.")
        return ""

    @property
    def stuck(self) -> bool:
        n = 2 * self.config.stuck_threshold
        return len(self._repeats) >= n and len(set(self._repeats[-n:])) == 1

    # -- the loop ----------------------------------------------------------
    def run(self, task: str, images: list[Image] | None = None) -> RunResult:
        """Run one user task to completion. Call again to continue the conversation.

        Images ride along with the task. Their content cannot be scanned like
        text (no OCR here), so each raises the conversation to at least
        AgentConfig.image_level - unmaskable, like a path rule - plus whatever
        the path rules say about the file it came from."""
        with telemetry.span("invoke_agent harness", {"gen_ai.operation.name": "invoke_agent",
                                                     "gen_ai.agent.name": "harness"}) as sp:
            self._cancel.clear()
            try:
                r = self._run(task, images or [])
            except KeyboardInterrupt:
                r = self._interrupted()
            finally:
                self._cancel.clear()
            u = r.usage
            sp.set_attributes({"harness.stop_reason": r.stop_reason, "harness.turns": r.turns,
                               "harness.level": str(r.level), "harness.providers": ",".join(r.providers_used),
                               "gen_ai.usage.input_tokens": u.input_tokens + u.cache_read_input_tokens,
                               "gen_ai.usage.output_tokens": u.output_tokens})
            if r.cost_usd is not None:
                sp.set_attribute("harness.cost_usd", r.cost_usd)
            return r

    def user_turns(self) -> list[int]:
        """Transcript positions of the user's own tasks (not harness notes)."""
        return [i for i, m in enumerate(self.transcript)
                if isinstance(m, UserMessage) and not m.text.startswith("[Stop hook]")]

    def branch(self, upto: int, session: Any = None) -> None:
        """Continue from transcript[:upto] (a user-turn boundary), writing to
        `session` from now on. The level never goes down."""
        if upto not in self.user_turns() and upto != len(self.transcript):
            raise ValueError("a branch must start at a user turn")
        self.transcript = self.transcript[:upto]
        self.session = session
        self._files_changed = []
        self.pending_notes.append("the conversation was branched: messages after this point in the old "
                                  "branch are gone, but files may still reflect them; re-read before editing.")

    def cancel(self) -> None:
        """Stop the running task from another thread: the model stream is cut
        at the next chunk, running commands are killed, and run() returns
        stop_reason 'interrupted' with a valid transcript."""
        from harness.tools.builtin import kill_running

        self._cancel.set()
        kill_running()

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise KeyboardInterrupt

    def _interrupted(self) -> RunResult:
        """Ctrl-C: stop running commands and leave a valid transcript - every
        tool call gets a result - so the conversation can simply continue."""
        from harness.tools.builtin import kill_running

        kill_running()
        last = self.transcript[-1] if self.transcript else None
        if isinstance(last, AssistantMessage) and last.tool_calls:
            self._append(ToolResultsMessage([ToolResult(c.id, "Interrupted by the user before this finished.", True)
                                             for c in last.tool_calls], self.level))
        self.pending_notes.append("the user interrupted your last task (Ctrl-C). Do not resume it unless asked; "
                                  "check the state of files you were changing.")
        self.trace.log("interrupted")
        return RunResult("", "interrupted", 0, Usage(), None, self.level)

    def _delta_with_cancel(self, kind: str, chunk: str) -> None:
        self._check_cancel()  # raising inside the stream aborts the request
        if self.on_delta:
            self.on_delta(kind, chunk)

    def _run(self, task: str, images: list[Image]) -> RunResult:
        if self.pending_notes:
            task = "\n".join(f"[Note: {n}]" for n in self.pending_notes) + "\n\n" + task
            self.pending_notes = []
        submit = self.hooks.fire("UserPromptSubmit", prompt=task)
        if submit.block:
            self.trace.log("hook_blocked", hook_event="UserPromptSubmit", reason=submit.reason)
            return RunResult(submit.reason, "blocked_by_hook", 0, Usage(), 0.0, self.level, [])
        if submit.context:
            task += f"\n\n{submit.context}"
        level = self._classify(task, None, 0, "user task")
        from harness.mentions import text_paths

        for path in text_paths(task):  # files attached with @path: their path rules apply too
            level = max(level, self._classify("", path, 0, f"@{path}"))
        for img in images:
            level = max(level, self._classify("", img.source or None, int(self.config.image_level),
                                              f"image {img.source or img.media_type}"))
        self._append(UserMessage(task, level, list(images)))
        self.trace.log("user", content=task, level=str(level))
        usage, cost, cost_known = Usage(), 0.0, True
        used: list[str] = []
        last_text, turns, stop_blocks = "", 0, 0
        self._files_changed = []

        def result(stop: str, fire: bool = True, unresolved: str = "") -> RunResult:
            if fire:
                self.hooks.fire("Stop", stop_reason=stop, last_message=last_text,
                                files_changed=list(self._files_changed), stop_hook_active=stop_blocks > 0)
            return RunResult(last_text, stop, turns, usage, cost if cost_known else None, self.level, used,
                             unresolved)

        while turns < self.config.max_turns:
            self._check_cancel()
            try:
                provider = self._select_provider()
            except NoProviderCleared as exc:
                self.trace.log("blocked", level=str(self.level), reason=str(exc))
                last_text = str(exc)
                return result("blocked")
            turns += 1
            if provider.id not in used:
                used.append(provider.id)

            compact_usage = self._maybe_compact(provider)
            if compact_usage is not None:
                usage.add(compact_usage)
                c = provider.cost(compact_usage)
                cost_known = cost_known and c is not None
                cost += c or 0.0

            tools = self._provider_tools()
            with telemetry.span(f"chat {provider.model}", {
                    "gen_ai.operation.name": "chat", "gen_ai.provider.name": provider.id,
                    "gen_ai.request.model": provider.model, "harness.level": str(self.level)}) as sp:
                turn = provider.complete(self.system, tools, self.transcript, self._delta_with_cancel)
                sp.set_attributes({"gen_ai.usage.input_tokens": turn.usage.input_tokens,
                                   "gen_ai.usage.output_tokens": turn.usage.output_tokens,
                                   "gen_ai.response.finish_reasons": [turn.stop],
                                   "harness.tool_calls": len(turn.tool_calls)})
            usage.add(turn.usage)
            u = turn.usage
            self._last_prompt_tokens = u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens
            c = provider.cost(turn.usage)
            if c is None:
                cost_known = False
            else:
                cost += c
            self._append(AssistantMessage(turn.text, turn.tool_calls, turn.raw, provider.id, self.level))
            self.trace.log("assistant", provider=provider.id, stop=turn.stop, text=turn.text)
            if turn.text:
                last_text = turn.text

            if turn.stop == TOOL_USE and turn.tool_calls:
                self._check_cancel()  # cancelled while the reply streamed: do not start its tools
                self._append(self._run_tools(turn.tool_calls))
                self._check_cancel()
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
                self._append(ToolResultsMessage([
                    ToolResult(c.id, f"Not executed: turn ended with stop_reason={turn.stop}.", True)
                    for c in turn.tool_calls
                ]))
            stop = turn.stop if turn.stop != TOOL_USE else END
            if stop == END:
                # Stop hooks may refuse the finish (e.g. a test gate). The model
                # gets the reason as a new message and keeps working.
                gate = self.hooks.fire("Stop", stop_reason=stop, last_message=last_text,
                                       files_changed=list(self._files_changed),
                                       stop_hook_active=stop_blocks > 0)
                if gate.block and stop_blocks < self.config.max_stop_blocks:
                    stop_blocks += 1
                    note = f"[Stop hook] You are not done yet:\n{gate.reason}"
                    self.trace.log("hook_blocked", hook_event="Stop", attempt=stop_blocks, reason=gate.reason)
                    self._append(UserMessage(note, self._classify(note, None, 0, "stop hook")))
                    continue
                if gate.block:
                    self.trace.log("stop_gate_exhausted", attempts=stop_blocks, reason=gate.reason)
                return result(stop, fire=False, unresolved=gate.reason if gate.block else "")
            return result(stop)

        self.trace.log("max_turns_reached", turns=turns)
        return result("max_turns")

    def count_context_tokens(self) -> int | None:
        provider = self.router.select(self.level, self.residual, self.required_quality)
        return provider.count_tokens(self.system, list(self.tools.tools.values()), self.transcript)
