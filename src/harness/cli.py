"""Interactive REPL: `uv run harness --workspace ./sandbox`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from harness.agent import Agent, AgentConfig
from harness.tools.builtin import Workspace, default_registry
from harness.trace import Trace


def ask_approval(name: str, tool_input: dict[str, Any]) -> bool:
    preview = json.dumps(tool_input, ensure_ascii=False, indent=2)
    if len(preview) > 1500:
        preview = preview[:1500] + "\n..."
    print(f"\n[approval] {name}\n{preview}")
    return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}


def main() -> None:
    import anthropic

    parser = argparse.ArgumentParser(description="A small agent harness on the Claude API.")
    parser.add_argument("--workspace", default="./sandbox", help="Directory the agent may touch.")
    parser.add_argument("--model", default=AgentConfig.model)
    parser.add_argument("--effort", default=AgentConfig.effort)
    parser.add_argument("--yolo", action="store_true", help="Skip approval prompts (careful).")
    args = parser.parse_args()

    root = Path(args.workspace)
    root.mkdir(parents=True, exist_ok=True)
    trace_path = Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"

    agent = Agent(
        client=anthropic.Anthropic().beta.messages,
        tools=default_registry(Workspace(root)),
        config=AgentConfig(model=args.model, effort=args.effort),
        approver=(lambda *_: True) if args.yolo else ask_approval,
        trace=Trace(trace_path),
        on_text=lambda t: print(f"\nclaude> {t}"),
    )
    print(f"workspace: {root.resolve()}  trace: {trace_path}  (Ctrl-D to quit)")
    while True:
        try:
            task = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not task:
            continue
        result = agent.run(task)
        u = result.usage
        print(f"\n[{result.stop_reason} | turns={result.turns} | in={u.input_tokens} "
              f"cache_read={u.cache_read_input_tokens} out={u.output_tokens}]")


if __name__ == "__main__":
    main()
