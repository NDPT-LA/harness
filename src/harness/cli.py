"""Interactive REPL: `uv run harness --workspace ./sandbox`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from harness.agent import Agent, AgentConfig
from harness.permissions import PermissionPolicy
from harness.pricing import cost_usd
from harness.tools.builtin import DockerShell, LocalShell, Workspace, default_registry
from harness.tools.memory import MemoryStore, memory_tool
from harness.trace import Trace


def ask_approval(name: str, tool_input: dict[str, Any]) -> bool:
    _last_kind[0] = ""
    preview = json.dumps(tool_input, ensure_ascii=False, indent=2)
    if len(preview) > 1500:
        preview = preview[:1500] + "\n..."
    print(f"\n[approval] {name}\n{preview}")
    return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}


DIM, RESET = "\033[2m", "\033[0m"
_last_kind: list[str] = [""]


def print_delta(kind: str, chunk: str) -> None:
    """Stream tokens to the terminal; reasoning summaries are dimmed."""
    if kind != _last_kind[0]:
        print(f"\n{DIM}[thinking]{RESET} " if kind == "thinking" else "\nclaude> ", end="")
        _last_kind[0] = kind
    print(f"{DIM}{chunk}{RESET}" if kind == "thinking" else chunk, end="", flush=True)


def print_tool(name: str, tool_input: dict[str, Any], result: str, is_error: bool) -> None:
    _last_kind[0] = ""
    arg = json.dumps(tool_input, ensure_ascii=False)
    arg = arg if len(arg) <= 120 else arg[:117] + "..."
    first = result.splitlines()[0] if result else ""
    mark = "x" if is_error else "ok"
    print(f"\n{DIM}  -> {name} {arg}  [{mark}] {first[:100]}{RESET}", end="")


def main() -> None:
    import anthropic

    parser = argparse.ArgumentParser(description="A small agent harness on the Claude API.")
    parser.add_argument("--workspace", default="./sandbox", help="Directory the agent may touch.")
    parser.add_argument("--model", default=AgentConfig.model)
    parser.add_argument("--effort", default=AgentConfig.effort)
    parser.add_argument("--yolo", action="store_true", help="Skip approval prompts (careful).")
    parser.add_argument("--docker", action="store_true", help="Run shell commands in a Docker sandbox.")
    parser.add_argument("--memory-dir", default=".harness/memory",
                        help="Persistent memory directory ('' to disable).")
    args = parser.parse_args()

    root = Path(args.workspace)
    root.mkdir(parents=True, exist_ok=True)
    trace_path = Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"

    tools = default_registry(Workspace(root), DockerShell() if args.docker else LocalShell())
    if args.memory_dir:
        tools.register(memory_tool(MemoryStore(args.memory_dir)))

    agent = Agent(
        client=anthropic.Anthropic().beta.messages,
        tools=tools,
        config=AgentConfig(model=args.model, effort=args.effort),
        approver=(lambda *_: True) if args.yolo else PermissionPolicy().approver(ask_approval),
        trace=Trace(trace_path),
        on_delta=print_delta,
        on_tool=print_tool,
    )
    print(f"workspace: {root.resolve()}  trace: {trace_path}")
    print("commands: /tokens (context size)  Ctrl-D to quit")
    while True:
        try:
            task = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not task:
            continue
        if task == "/tokens":
            if agent.messages:
                print(f"next request input: {agent.count_context_tokens():,} tokens")
            else:
                print("no conversation yet")
            continue
        _last_kind[0] = ""
        result = agent.run(task)
        u = result.usage
        cost = cost_usd(agent.config.model, u)
        cost_s = f" | ${cost:.4f}" if cost is not None else ""
        print(f"\n\n[{result.stop_reason} | turns={result.turns} | in={u.input_tokens} "
              f"cache_read={u.cache_read_input_tokens} cache_write={u.cache_creation_input_tokens} "
              f"out={u.output_tokens}{cost_s}]")


if __name__ == "__main__":
    main()
