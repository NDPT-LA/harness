"""A plan the agent keeps: the todo_write tool, a reminder, and a Stop gate.

    todo_write(items=[{"text": "read the failing test", "status": "done"},
                      {"text": "fix parse_duration", "status": "in_progress"},
                      {"text": "run the tests", "status": "pending"}])

Small models lose track of multi-step tasks: they do step one and declare
victory. Three parts help:
- the tool itself: writing the plan down makes the model enumerate the steps;
- a reminder: after several tool calls without touching the plan, the
  current list is appended to a tool result (just in time, like nested
  AGENTS.md files, so the system prompt and the prompt cache stay stable);
- a Stop gate: finishing with items still open is refused once, with the
  list. Items that turned out unnecessary can be marked "dropped".

The list replaces the previous one on every call (as in Claude Code's
TodoWrite): the model always states the whole plan, so nothing is lost by
an incremental update gone wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from harness.hooks import HookEvent, HookManager, HookResult
from harness.tools.base import Tool

Status = Literal["pending", "in_progress", "done", "dropped"]
_MARK = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "dropped": "[-]"}


class TodoItem(BaseModel):
    text: str = Field(description="One concrete step.")
    status: Status = "pending"


class TodoInput(BaseModel):
    items: list[TodoItem] = Field(description="The whole plan, in order. Replaces the previous list.")


@dataclass
class TodoList:
    items: list[TodoItem] = field(default_factory=list)
    calls_since_update: int = 0
    updated_this_task: bool = False  # the gate only enforces a plan made for the current task
    gated_this_task: bool = False

    @property
    def open(self) -> list[TodoItem]:
        return [i for i in self.items if i.status in ("pending", "in_progress")]

    def render(self) -> str:
        if not self.items:
            return "(no plan)"
        return "\n".join(f"{_MARK[i.status]} {i.text}" for i in self.items)


DESCRIPTION = (
    "Keep a plan for multi-step tasks. Call it at the start with every step as 'pending', then again "
    "whenever a step starts ('in_progress') or ends ('done'; 'dropped' if it turned out unnecessary). "
    "Each call replaces the whole list. Skip it for one-step tasks."
)


def todo_tool(todo: TodoList) -> Tool:
    def run(args: TodoInput) -> str:
        todo.items = list(args.items)
        todo.calls_since_update = 0
        todo.updated_this_task = True
        left = len(todo.open)
        return todo.render() + (f"\n\n{left} step(s) open." if left else "\n\nAll steps done.")

    return Tool("todo_write", DESCRIPTION, TodoInput, run, parallel_safe=False)


def install(hooks: HookManager, todo: TodoList, remind_every: int = 6) -> None:
    """Register the reminder (PostToolUse) and the Stop gate."""

    def remind(ev: HookEvent) -> HookResult | None:
        if ev.tool_name == "todo_write":
            return None
        todo.calls_since_update += 1
        if todo.open and todo.calls_since_update >= remind_every:
            todo.calls_since_update = 0
            return HookResult(context=f"[plan] Your current plan:\n{todo.render()}\n"
                                      "Update it with todo_write when a step is done.")
        return None

    def new_task(ev: HookEvent) -> None:
        todo.updated_this_task = todo.gated_this_task = False
        todo.calls_since_update = 0

    def gate(ev: HookEvent) -> HookResult | None:
        if not todo.open or not todo.updated_this_task or todo.gated_this_task:
            return None  # one reminder per task: the model may know better
        todo.gated_this_task = True
        return HookResult(block=True, reason=(
            f"Your plan still has open steps:\n{todo.render()}\n"
            "Do them, or mark them 'done' / 'dropped' with todo_write, then finish."))

    hooks.register("UserPromptSubmit", new_task, name="todo-reset")
    hooks.register("PostToolUse", remind, name="todo-reminder")
    hooks.register("Stop", gate, name="todo-gate")
