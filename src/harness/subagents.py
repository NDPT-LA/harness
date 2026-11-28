"""Sub-agents: a `delegate` tool that runs a task in a fresh, isolated Agent.

Why: reading 30 files to answer one question fills the lead agent's context
with noise. A sub-agent does the reading in its own context and hands back
only a short report. Several delegate calls in one turn run concurrently.

Sub-agents get read-only tools and cannot delegate further (depth = 1).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, Field

from harness.agent import Agent, AgentConfig
from harness.router import Router
from harness.sensitivity import Detector, Level
from harness.tools.base import Tool, ToolContext, ToolOutcome, ToolRegistry
from harness.trace import Trace
from harness.transcript import Usage

SUBAGENT_SYSTEM = (
    "You are a sub-agent working for a lead agent. Complete the task you are given using "
    "your tools, then reply with a concise report: findings, evidence (file paths, line "
    "numbers), and anything uncertain. Your final message is the only thing the lead sees, "
    "so make it self-contained. You cannot ask questions."
)


class DelegateInput(BaseModel):
    task: str = Field(description="A complete, self-contained instruction for the sub-agent. "
                                  "It sees none of your conversation, so include all context it needs.")


class UsageSink:
    """Thread-safe accumulator for sub-agent token usage and cost."""

    def __init__(self) -> None:
        self.usage = Usage()
        self.cost_usd = 0.0
        self.cost_known = True
        self.runs = 0
        self._lock = threading.Lock()

    def add(self, u: Usage, cost: float | None) -> None:
        with self._lock:
            self.runs += 1
            self.usage.add(u)
            if cost is None:
                self.cost_known = False
            else:
                self.cost_usd += cost


def delegate_tool(
    router: Router | Any,
    make_tools: Callable[[], ToolRegistry],
    config: AgentConfig | None = None,
    sink: UsageSink | None = None,
    trace_dir: str | None = None,
    detector: Detector | None = None,
) -> Tool:
    """`router` is shared with the lead (a Provider also works)."""
    base = config or AgentConfig()
    counter = {"n": 0}
    lock = threading.Lock()

    def run(args: DelegateInput, ctx: ToolContext) -> ToolOutcome:
        with lock:
            counter["n"] += 1
            n = counter["n"]
        tools = make_tools()
        if "delegate" in tools.tools:
            raise ValueError("sub-agent tool set must not include delegate")
        trace = Trace(f"{trace_dir}/subagent-{n}.jsonl" if trace_dir else None)
        # The task is written from the lead's context, so the sub-agent starts
        # at the lead's current sensitivity - it may not go to a less-cleared
        # provider than the lead is using.
        sub_config = replace(base, system=SUBAGENT_SYSTEM, max_turns=min(base.max_turns, 20),
                             floor=max(base.floor, Level(ctx.level)))
        agent = Agent(router, tools, sub_config, trace=trace, detector=detector)
        result = agent.run(args.task)
        if sink:
            sink.add(result.usage, result.cost_usd)
        status = "" if result.stop_reason == "end_turn" else f"[sub-agent stopped: {result.stop_reason}]\n"
        # The report may paraphrase anything the sub-agent read, so it carries
        # the sub-agent's final level back to the lead.
        return ToolOutcome(status + (result.final_text or "(no report)"),
                           is_error=result.stop_reason == "blocked", level=int(result.level))

    return Tool(
        name="delegate",
        description=(
            "Hand a self-contained research or reading task to a sub-agent with its own fresh "
            "context and read-only tools; returns its written report. Use it when a task needs "
            "a lot of reading whose details you do not need to keep (exploring a codebase, "
            "surveying many files). Call it several times in one turn to run independent "
            "tasks in parallel. Do not use it for small lookups you can do with one tool call."
        ),
        input_model=DelegateInput,
        fn=run,
        parallel_safe=True,
        wants_context=True,
    )


# -- writing sub-agents --------------------------------------------------------
# A sub-agent that may edit works in its own copy of the workspace (like a git
# worktree, but it also works without git). The lead gets a diff, not the
# changes: it applies them with apply_changes, which needs approval and goes
# through checkpoints like any other edit. Several such sub-agents can run in
# parallel without stepping on each other; a change set whose files moved on
# since its copy was taken is refused instead of silently overwriting.

import difflib  # noqa: E402
import hashlib  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

WRITER_SYSTEM = (
    "You are a sub-agent working for a lead agent, in your own copy of the workspace. Make the change "
    "you are given with your tools and check it (run the tests if there are any). The lead reviews "
    "your diff and decides whether to apply it. Finish with a short report: what you changed, how you "
    "checked it, and anything uncertain. You cannot ask questions."
)
_COPY_IGNORE = {".git", ".harness", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}


def _digest(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


@dataclass
class ChangeSet:
    id: str
    files: dict[str, str | None]  # path -> new content (None: deleted)
    base: dict[str, str | None]  # path -> digest of the lead's file when the copy was taken
    diff: str
    level: int = 0


@dataclass
class ChangeStore:
    sets: dict[str, ChangeSet] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, cs_files, base, diff, level) -> ChangeSet:
        with self._lock:
            cs = ChangeSet(f"changes_{len(self.sets) + 1}", cs_files, base, diff, level)
            self.sets[cs.id] = cs
            return cs


def _snapshot(root: Path) -> dict[str, str]:
    out = {}
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if p.is_file() and not set(rel.parts) & _COPY_IGNORE:
            out[str(rel)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _diff(root: Path, copy: Path, paths: list[str]) -> str:
    parts = []
    for rel in paths:
        def lines(p: Path) -> list[str]:
            try:
                return p.read_text().splitlines(keepends=True) if p.is_file() else []
            except UnicodeDecodeError:
                return ["(binary file)\n"]
        parts.append("".join(difflib.unified_diff(lines(root / rel), lines(copy / rel), f"a/{rel}", f"b/{rel}")))
    return "\n".join(x for x in parts if x)


class DelegateEditInput(BaseModel):
    task: str = Field(description="A complete, self-contained description of the change to make. The sub-agent "
                                  "sees none of your conversation.")


def delegate_edit_tool(router: Router | Any, root: str | Path, make_tools: Callable[[Path], ToolRegistry],
                       store: ChangeStore, approver: Callable[..., Any] | None = None,
                       config: AgentConfig | None = None, sink: UsageSink | None = None,
                       trace_dir: str | None = None, detector: Detector | None = None) -> Tool:
    """`make_tools(copy_root)` builds the sub-agent's tools on its copy (file
    tools and shell). Edits inside the copy need no approval; other calls
    that need approval go to `approver` (the lead's policy)."""
    root = Path(root).resolve()
    base_cfg = config or AgentConfig()
    counter = {"n": 0}
    lock = threading.Lock()

    def approve(name: str, tool_input: dict, **kw: Any) -> Any:
        if name in ("edit_file", "write_file"):
            return True  # only the copy is touched
        return approver(name, tool_input, **kw) if approver else True

    def run(args: DelegateEditInput, ctx: ToolContext) -> ToolOutcome:
        with lock:
            counter["n"] += 1
            n = counter["n"]
        with tempfile.TemporaryDirectory(prefix="harness-subagent-") as tmp:
            copy = Path(tmp) / "ws"
            shutil.copytree(root, copy, ignore=lambda _d, names: {x for x in names if x in _COPY_IGNORE})
            before = _snapshot(copy)
            tools = make_tools(copy)
            for banned in ("delegate", "delegate_edit", "apply_changes"):
                tools.tools.pop(banned, None)
            sub_config = replace(base_cfg, system=WRITER_SYSTEM, max_turns=min(base_cfg.max_turns, 25),
                                 floor=max(base_cfg.floor, Level(ctx.level)))
            agent = Agent(router, tools, sub_config, approver=approve, detector=detector,
                          trace=Trace(f"{trace_dir}/subagent-edit-{n}.jsonl" if trace_dir else None))
            result = agent.run(args.task)
            if sink:
                sink.add(result.usage, result.cost_usd)
            after = _snapshot(copy)
            changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
            report = result.final_text or "(no report)"
            if result.stop_reason != "end_turn":
                report = f"[sub-agent stopped: {result.stop_reason}]\n{report}"
            if not changed:
                return ToolOutcome(f"{report}\n\n(no files changed)", level=int(result.level))
            files = {}
            for rel in changed:
                p = copy / rel
                try:
                    files[rel] = p.read_text() if p.is_file() else None
                except UnicodeDecodeError:
                    return ToolOutcome(f"{report}\n\nThe sub-agent changed a binary file ({rel}); "
                                       "change sets only carry text.", is_error=True, level=int(result.level))
            diff = _diff(root, copy, changed)
            cs = store.add(files, {rel: _digest(root / rel) for rel in changed}, diff, int(result.level))
        shown = diff if len(diff) <= 15_000 else diff[:15_000] + "\n...[diff truncated]"
        return ToolOutcome(f"{report}\n\nChange set {cs.id} ({len(changed)} file(s)), NOT applied yet:\n"
                           f"```diff\n{shown}\n```\nReview it; apply with apply_changes(id=\"{cs.id}\").",
                           level=int(result.level))

    return Tool("delegate_edit",
                "Hand a self-contained code change to a sub-agent that works in its own copy of the workspace "
                "(it can edit and run tests there). Returns its report and a diff; nothing changes in the real "
                "workspace until you call apply_changes. Several calls in one turn run in parallel.",
                DelegateEditInput, run, parallel_safe=True, wants_context=True)


class ApplyChangesInput(BaseModel):
    id: str = Field(description="The change set id returned by delegate_edit.")


def apply_changes_tool(root: str | Path, store: ChangeStore) -> Tool:
    root = Path(root).resolve()

    def run(args: ApplyChangesInput) -> ToolOutcome:
        cs = store.sets.get(args.id)
        if cs is None:
            return ToolOutcome(f"Unknown change set {args.id!r}.", is_error=True)
        moved = [rel for rel, digest in cs.base.items() if _digest(root / rel) != digest]
        if moved:
            return ToolOutcome(f"Not applied: {', '.join(moved)} changed since the sub-agent's copy was taken. "
                               "Ask for the change again, or make it yourself.", is_error=True)
        for rel, content in cs.files.items():
            target = (root / rel).resolve()
            if root not in target.parents:
                return ToolOutcome(f"Not applied: {rel} is outside the workspace.", is_error=True)
            if content is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
        del store.sets[args.id]
        return ToolOutcome(f"Applied {args.id}: {', '.join(cs.files)}")

    return Tool("apply_changes", "Apply a change set from delegate_edit to the workspace.", ApplyChangesInput, run,
                requires_approval=True, trusted_output=True)
