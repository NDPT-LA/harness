"""Lifecycle hooks: run your code at fixed points of the agent loop.

Event names follow Claude Code's, which Codex and others adopted:

    SessionStart       the CLI started or resumed a session
    UserPromptSubmit   before a task is sent; may block it or add context
    PreToolUse         an approved tool call is about to run; may block it
    PostToolUse        a tool call finished; may add context to its result
    Stop               the agent is about to finish a task; may block it, and
                       the reason goes back to the model so it keeps working
                       (e.g. "tests fail: ..."). Capped by AgentConfig.max_stop_blocks.

Two kinds of hooks:
- Python callables: fn(event: HookEvent) -> HookResult | None
- Shell commands from harness.toml, Claude Code-style:

      [[hooks.PostToolUse]]
      matcher = "edit_file|write_file"     # regex on the tool name; omit for all
      command = "ruff check --quiet ."
      timeout = 60

  The command gets the event as JSON on stdin and runs in the workspace.
  Exit 0: continue (stdout is added as context for UserPromptSubmit and
  PostToolUse). Exit 2: block, with stderr as the reason the model sees.
  Any other exit code: a warning in the trace; the agent continues.

Hook output that reaches the model goes through the same sensitivity
classification as tool results.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

EVENTS = ("SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "Stop")


@dataclass
class HookEvent:
    event: str
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_result: str | None = None
    is_error: bool | None = None
    prompt: str | None = None
    stop_reason: str | None = None
    last_message: str | None = None
    files_changed: list[str] | None = None  # paths edited/written this task (Stop)
    stop_hook_active: bool | None = None  # True when the agent continues because a Stop hook blocked
    session_id: str | None = None
    cwd: str | None = None


@dataclass
class HookResult:
    block: bool = False
    reason: str = ""  # why it was blocked (shown to the model / user)
    context: str = ""  # extra text added for the model


@dataclass
class _Hook:
    event: str
    fn: Callable[[HookEvent], HookResult | None]
    matcher: re.Pattern[str] | None
    name: str


@dataclass
class HookManager:
    cwd: Path | None = None
    session_id: str | None = None
    on_warning: Callable[[str], None] | None = None
    _hooks: list[_Hook] = field(default_factory=list)

    def register(self, event: str, fn: Callable[[HookEvent], HookResult | None],
                 matcher: str | None = None, name: str | None = None) -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown hook event {event!r}; choose from {', '.join(EVENTS)}")
        rx = re.compile(f"^(?:{matcher})$") if matcher and matcher != "*" else None
        self._hooks.append(_Hook(event, fn, rx, name or str(getattr(fn, "__name__", "hook"))))

    def register_command(self, event: str, command: str, matcher: str | None = None, timeout: int = 60) -> None:
        def run(ev: HookEvent) -> HookResult | None:
            try:
                proc = subprocess.run(command, shell=True, cwd=self.cwd, input=json.dumps(asdict(ev)),
                                      capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                self._warn(f"hook timed out after {timeout}s: {command}")
                return None
            if proc.returncode == 2:
                return HookResult(block=True, reason=proc.stderr.strip() or f"blocked by hook: {command}")
            if proc.returncode != 0:
                self._warn(f"hook exited {proc.returncode}: {command}: {proc.stderr.strip()[:300]}")
                return None
            return HookResult(context=proc.stdout.strip())

        self.register(event, run, matcher, name=command)

    @classmethod
    def from_config(cls, section: dict[str, Any], cwd: Path | None = None) -> HookManager:
        mgr = cls(cwd=cwd)
        for event, entries in section.items():
            for e in entries:
                unknown = set(e) - {"matcher", "command", "timeout"}
                if unknown or "command" not in e:
                    raise ValueError(f"hook entry for {event} needs 'command' (unknown keys: {sorted(unknown)})")
                mgr.register_command(event, e["command"], e.get("matcher"), e.get("timeout", 60))
        return mgr

    def _warn(self, msg: str) -> None:
        if self.on_warning:
            self.on_warning(msg)

    def fire(self, event: str, **data: Any) -> HookResult:
        """Run matching hooks in order. The first block wins; contexts are joined."""
        ev = HookEvent(event=event, session_id=self.session_id,
                       cwd=str(self.cwd) if self.cwd else None, **data)
        contexts: list[str] = []
        for h in self._hooks:
            if h.event != event:
                continue
            if h.matcher and not (ev.tool_name and h.matcher.match(ev.tool_name)):
                continue
            try:
                res = h.fn(ev)
            except Exception as exc:  # a broken hook must not kill the agent
                self._warn(f"hook {h.name} raised {type(exc).__name__}: {exc}")
                continue
            if res is None:
                continue
            if res.block:
                return HookResult(block=True, reason=res.reason, context="\n".join(contexts))
            if res.context:
                contexts.append(res.context)
        return HookResult(context="\n".join(contexts))
