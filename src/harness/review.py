"""Review gate: before the agent finishes, a reviewer agent reads the request
and the diff, and either approves or sends back concrete problems.

Tests only check what they test. In the eval, a slugify implementation
passed its visible tests and still mishandled "Đ" and repeated dashes - a
reviewer reading the spec next to the code can catch that. The reviewer:
- starts fresh (it did not write the code, so it does not share the
  author's blind spots and is not anchored on its reasoning);
- has read-only tools on the same workspace;
- starts at the lead's sensitivity level, and the lead's level rises to the
  reviewer's afterwards (its verdict may paraphrase what it read);
- runs at most once per task: a second opinion, not an endless loop.

The diff is built from the content each file had before its first edit in
the task (captured by a PreToolUse hook), so it works without git.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.agent import Agent, AgentConfig
from harness.hooks import HookEvent, HookManager, HookResult
from harness.sensitivity import Level
from harness.tools.base import ToolRegistry
from harness.tools.builtin import Workspace, default_registry
from harness.trace import Trace

REVIEWER_SYSTEM = (
    "You review a change another agent made. You get the user's request and the diff; you can read "
    "files in the workspace. Check that the change does what the request asks, including edge cases "
    "the request or the docstrings mention, and that it does not break anything else or edit tests "
    "to make them pass. Do not rewrite the code yourself.\n"
    "Reply with APPROVE on the first line if the change is correct. Otherwise reply with REVISE on "
    "the first line, then a short list of concrete problems (input, what happens, what should happen)."
)

_MAX_DIFF = 12_000


def _read_only(root: Path) -> ToolRegistry:
    full, reg = default_registry(Workspace(root)), ToolRegistry()
    for n in ("list_dir", "read_file", "grep", "glob"):
        reg.register(full.tools[n])
    return reg


class ReviewGate:
    def __init__(self, router: Any, root: str | Path, detector: Any = None, trace_path: str | None = None,
                 lead: Agent | None = None, max_turns: int = 12,
                 on_verdict: Callable[[bool, str], None] | None = None):
        self.router = router
        self.root = Path(root)
        self.detector = detector
        self.trace_path = trace_path
        self.lead = lead  # set after the lead agent is built
        self.max_turns = max_turns
        self.on_verdict = on_verdict
        self._request = ""
        self._before: dict[str, str | None] = {}
        self._reviewed = False

    # -- hooks -------------------------------------------------------------
    def on_prompt(self, ev: HookEvent) -> None:
        self._request = ev.prompt or ""
        self._before = {}
        self._reviewed = False

    def on_pre_tool(self, ev: HookEvent) -> None:
        path = (ev.tool_input or {}).get("path")
        if not isinstance(path, str) or path in self._before:
            return
        try:
            self._before[path] = (self.root / path).read_text()
        except (OSError, UnicodeDecodeError):
            self._before[path] = None  # new file (or unreadable)

    def diff(self, paths: list[str]) -> str:
        parts = []
        for p in paths:
            try:
                after = (self.root / p).read_text().splitlines(keepends=True)
            except (OSError, UnicodeDecodeError):
                after = []
            before = (self._before.get(p) or "").splitlines(keepends=True)
            parts.append("".join(difflib.unified_diff(before, after, f"a/{p}", f"b/{p}")))
        out = "\n".join(x for x in parts if x)
        return out if len(out) <= _MAX_DIFF else out[:_MAX_DIFF] + "\n...[diff truncated]"

    def on_stop(self, ev: HookEvent) -> HookResult | None:
        if self._reviewed or not ev.files_changed:
            return None
        self._reviewed = True
        diff = self.diff(ev.files_changed)
        if not diff:
            return None
        floor = Level.PUBLIC
        if self.lead:
            floor = max(self.lead.level, self.lead.residual)
        reviewer = Agent(self.router, _read_only(self.root),
                         AgentConfig(system=REVIEWER_SYSTEM, max_turns=self.max_turns, floor=floor),
                         detector=self.detector, trace=Trace(self.trace_path))
        result = reviewer.run(f"# Request\n{self._request}\n\n# Diff\n```diff\n{diff}\n```\n\n"
                              f"# The author's summary\n{ev.last_message or '(none)'}")
        if self.lead:  # the verdict may paraphrase anything the reviewer read
            self.lead.level = max(self.lead.level, result.level)
            self.lead.residual = max(self.lead.residual, result.level)
        verdict = (result.final_text or "").strip()
        approved = result.stop_reason != "end_turn" or verdict.upper().startswith("APPROVE") or not verdict
        if self.on_verdict:
            self.on_verdict(approved, verdict)
        if approved:
            return None  # a reviewer that failed to run must not block the author
        return HookResult(block=True, reason=f"A reviewer read your change and found problems:\n{verdict}\n\n"
                                             "Fix them if they are real, then finish.")

    def install(self, hooks: HookManager) -> None:
        hooks.register("UserPromptSubmit", self.on_prompt, name="review-request")
        hooks.register("PreToolUse", self.on_pre_tool, matcher="edit_file|write_file", name="review-before")
        hooks.register("Stop", self.on_stop, name="review")
