# harness

A small, readable agent harness built directly on the Claude Messages API: no agent framework, just the loop, the tools, and the guardrails.

```
          ┌────────────────────────── harness ──────────────────────────┐
 task ──▶ │ system + tools + history ─▶ Claude ─▶ tool_use?              │
          │            ▲                          │ yes                  │
          │            │                          ▼                      │
          │      tool_result ◀── execute ◀── permission policy           │
          │            │          (sandbox,       │                      │
          │            │        sub-agents)       │ no                   │
          │   trace · usage/cost · compaction     ▼                      │
          └───────────────────────────────────── answer ─────────────────┘
```

## Features

- **Agent loop.** Handles every `stop_reason` (`tool_use`, `end_turn`, `max_tokens`, `refusal`, `pause_turn`, `compaction`). Parallel tool calls come back as one message. History is append-only, the number of turns is capped, and tool errors are sent back to the model instead of crashing the loop.
- **Streaming.** Text and reasoning summaries stream live. Tool inputs stream as they are generated, are checked against pydantic schemas on arrival, and a turn is retried if its tool JSON cannot be parsed.
- **Context management.** Server-side compaction, with optional clearing of old tool results. Token counting via `/tokens`. Prompt caching works because the request prefix never changes between turns.
- **Permissions.** Ordered allow / ask / deny rules. Shell commands chained with `;`, `&&`, `|`, `$(…)` or redirects are never auto-allowed. A denial reaches the model with its reason.
- **Sandbox.** File tools cannot leave the workspace. Optionally, shell commands run in a throwaway Docker container with no network, resource limits and only the workspace mounted.
- **Memory.** Persistent memory across sessions through Anthropic's `memory_20250818` tool, stored in a local directory.
- **Sub-agents.** A `delegate` tool runs a task in a fresh agent with read-only tools and its own context, and returns only its report. Several delegations in one turn run in parallel.
- **Observability.** A JSONL trace of every event (one file per sub-agent) and per-task token and dollar cost.

## Quick start

```bash
uv sync
export ANTHROPIC_API_KEY=sk-ant-...      # or: ant auth login
uv run harness --workspace ./sandbox
```

```
you> create fizzbuzz.py with pytest tests and make them pass
```

### CLI options

| Flag | Default | |
|---|---|---|
| `--workspace DIR` | `./sandbox` | The only directory the agent's file tools can touch |
| `--model` | `claude-opus-5-5` | |
| `--effort` | `high` | `low` · `medium` · `high` · `xhigh` · `max` |
| `--docker` | off | Run shell commands in a Docker sandbox |
| `--memory-dir DIR` | `.harness/memory` | `''` disables memory |
| `--no-subagents` | | Disable the `delegate` tool |
| `--yolo` | | Skip all approval prompts |

In the REPL, `/tokens` shows the size of the next request.

## Use as a library

```python
import anthropic
from harness import Agent, AgentConfig
from harness.permissions import PermissionPolicy
from harness.tools.builtin import Workspace, default_registry

agent = Agent(
    client=anthropic.Anthropic().beta.messages,
    tools=default_registry(Workspace("./sandbox")),
    config=AgentConfig(effort="medium"),
    approver=PermissionPolicy().approver(lambda name, inp: input(f"{name}? ") == "y"),
)
result = agent.run("List the files and summarize what this project does.")
print(result.final_text, result.usage)
```

To add a tool, write a pydantic input model and a function:

```python
from pydantic import BaseModel
from harness import Tool

class Weather(BaseModel):
    city: str

registry.register(Tool("get_weather", "Get current weather for a city.", Weather,
                       lambda a: f"Sunny in {a.city}"))
```

## Layout

```
src/harness/
  agent.py          agent loop, request building, streaming
  tools/base.py     Tool, ToolRegistry (validation, dispatch)
  tools/builtin.py  list_dir, read_file, write_file, run_shell; Local/Docker shell
  tools/memory.py   memory_20250818 backend
  permissions.py    allow / ask / deny policy
  subagents.py      delegate tool
  pricing.py        token -> USD
  trace.py          JSONL tracing
  cli.py            interactive REPL
tests/              offline tests against a scripted fake client
```

## Tests

```bash
uv run pytest
```

The tests run offline: a scripted fake client replays model responses, so you can test edge cases such as path escapes, truncated tool calls, policy denials and runaway loops without an API key.

## License

MIT
