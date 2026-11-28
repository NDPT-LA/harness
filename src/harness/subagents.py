"""Sub-agents: a `delegate` tool that runs a task in a fresh, isolated Agent.

Why: reading 30 files to answer one question fills the lead agent's context
with noise. A sub-agent does the reading in its own context and hands back
only a short report. Several delegate calls in one turn run concurrently.

Sub-agents get read-only tools and cannot delegate further (depth = 1).
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any, Callable

from pydantic import BaseModel, Field

from harness.agent import Agent, AgentConfig, Usage
from harness.tools.base import Tool, ToolRegistry
from harness.trace import Trace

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
    """Thread-safe accumulator for sub-agent token usage."""

    def __init__(self) -> None:
        self.usage = Usage()
        self.runs = 0
        self._lock = threading.Lock()

    def add(self, u: Usage) -> None:
        with self._lock:
            self.runs += 1
            for f in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                setattr(self.usage, f, getattr(self.usage, f) + getattr(u, f))


def delegate_tool(
    client: Any,
    make_tools: Callable[[], ToolRegistry],
    config: AgentConfig | None = None,
    sink: UsageSink | None = None,
    trace_dir: str | None = None,
) -> Tool:
    base = config or AgentConfig()
    sub_config = replace(base, system=SUBAGENT_SYSTEM, max_turns=min(base.max_turns, 20))
    counter = {"n": 0}
    lock = threading.Lock()

    def run(args: DelegateInput) -> str:
        with lock:
            counter["n"] += 1
            n = counter["n"]
        tools = make_tools()
        if "delegate" in tools.tools:
            raise ValueError("sub-agent tool set must not include delegate")
        trace = Trace(f"{trace_dir}/subagent-{n}.jsonl" if trace_dir else None)
        agent = Agent(client, tools, sub_config, trace=trace)
        result = agent.run(args.task)
        if sink:
            sink.add(result.usage)
        status = "" if result.stop_reason == "end_turn" else f"[sub-agent stopped: {result.stop_reason}]\n"
        return status + (result.final_text or "(no report)")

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
    )
