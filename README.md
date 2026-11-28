# harness

A small, readable agent harness with no agent framework: just the loop, the tools, and the guardrails. It works with **Claude** and with any **OpenAI-compatible** endpoint, local (Ollama, LM Studio, vLLM, llama.cpp) or cloud (OpenAI, Gemini, OpenRouter, Groq, DeepSeek). Each request is routed to a model by **how sensitive the data in the conversation is**.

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

## Sensitivity-based routing

Every provider has a *clearance*. Everything that enters the conversation (the task, every tool result) is classified, and the conversation's level is the highest seen so far. Before **every** request the router picks a provider cleared for that level:

```
public  <  internal  <  confidential  <  restricted
                        (personal data)  (credentials, keys)

task: "refactor app.py"            level=public        -> claude (cleared: internal)
  read_file app.py                 level=public        -> claude
  read_file .env  (STRIPE_KEY=...) level=restricted    -> local  (cleared: restricted)
  ...rest of the session                               -> local
```

- **Only goes up.** Once a secret is in the history, it would be sent with every later request, so the session stays on the cleared provider.
- **Blocked, not leaked.** If no provider is cleared for the level, the run stops (`stop_reason="blocked"`) and nothing is sent.
- **Detection.** Path rules (`.env`, `*.pem`, your own globs), content rules (API keys, private keys, `PASSWORD=`, emails, phone numbers, Vietnamese citizen IDs, Luhn-valid card numbers), a per-session floor (`--level confidential`), and levels declared by tools.
- **Propagation.** A sub-agent's report carries the level of what the sub-agent read, even when it is paraphrased. Memory files remember the level they were written at.
- **Portable history.** The transcript is stored in a provider-neutral form and rendered per provider, so a session can move from cloud to local mid-task. Claude's own turns (thinking, compaction blocks) still go back to Claude unchanged.

Regexes miss paraphrased secrets, so treat path rules and the session floor as the primary control and content scanning as a safety net.

## Features

- **Any model.** Claude (with adaptive thinking, effort, prompt caching, compaction and refusal fallbacks), or any OpenAI-compatible chat endpoint with tool calling, including the reasoning stream from local reasoning models.
- **Models without tool calling.** `tool_calling = "text"` describes the tools in the system prompt and parses `<tool_call>{json}</tool_call>` blocks out of the reply, the way mini-swe-agent and OpenHands do. A stop sequence keeps the model from inventing results, and malformed blocks go back to the model as errors so it can fix its format.
- **Coding tools.** `read_file`, `list_dir`, `grep`, `glob`, `edit_file` (exact-string replace that must match once), `write_file` and `run_shell`.
- **Project instructions.** `~/.harness/AGENTS.md` and `<workspace>/AGENTS.md` go into the system prompt. A nested `AGENTS.md` is added to a tool result the first time a tool touches its directory, so the system prompt (and the prompt cache) never changes mid-session.
- **Sessions.** Every message is appended to `.harness/sessions/<id>.jsonl` (owner-only permissions, fsync'd), so `--resume last` or `--resume <id>` continues a session, including its sensitivity level. `--sessions` lists them.
- **Client-side compaction.** For providers without server-side compaction (`context_window` set in the config), the agent asks the current provider for a summary once a request uses 80% of the window. It then appends a compaction marker: history stays append-only, and the summary keeps the conversation's sensitivity level.
- **Checkpoints.** Before `edit_file`, `write_file` or `run_shell` runs, the workspace is snapshotted into a shadow git repo under `.harness/checkpoints/`. Your own repo is untouched, and the folder does not need to be a repo. `/checkpoints` lists the snapshots, and `/restore N` rolls files back. The state before a restore is saved first, so a restore can itself be undone.
- **Hooks.** `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse` and `Stop`, using Claude Code's event names, either as Python callables or as shell commands in `harness.toml`. A command receives the event as JSON on stdin. Exit code 2 blocks the action, with stderr as the reason. Stdout is added as context, for example lint output after an edit.
- **MCP.** Tools from Model Context Protocol servers (stdio or streamable HTTP, `[mcp.servers.*]` in the config) become `mcp__<server>__<tool>`. Inputs are validated against the server's JSON Schema and calls go through approval. Each server can declare a sensitivity `level` for everything it returns.
- **Skills.** `SKILL.md` folders in `~/.harness/skills`, `<workspace>/.harness/skills` or `<workspace>/.claude/skills`. Only names and descriptions go into the system prompt; the model loads a skill's full instructions (or its files) with the `skill` tool when a task matches.
- **Stuck detection.** When the same tool call keeps returning the same result, the model gets a warning, and the run stops if it carries on.
- **Agent loop.** Handles every `stop_reason` (`tool_use`, `end_turn`, `max_tokens`, `refusal`, `pause_turn`, `compaction`). Parallel tool calls come back as one message. History is append-only, the number of turns is capped, and tool errors are sent back to the model instead of crashing the loop.
- **Streaming.** Text and reasoning summaries stream live. Tool inputs stream as they are generated, are checked against pydantic schemas on arrival, and a turn is retried if its tool JSON cannot be parsed.
- **Context management.** Server-side compaction, with optional clearing of old tool results. Token counting via `/tokens`. Prompt caching works because the request prefix never changes between turns.
- **Permissions.** Ordered allow / ask / deny rules (add your own under `[[permissions.rules]]` in `harness.toml`; tool and pattern are globs) and four modes, switchable live with `/mode`: `default`, `auto-edit` (file edits do not ask), `plan` (read-only; the model is told to present a plan), `yolo` (nothing asks; deny rules still hold). Shell commands chained with `;`, `&&`, `|`, `$(…)` or redirects are never auto-allowed. A denial reaches the model with its reason.
- **Risk self-assessment** (OpenHands-style, opt-in). Tools that need approval get a required `security_risk` argument (`low`, `medium` or `high`), so the model rates its own call in the same request. The rating is shown in the approval prompt, and with `auto_allow_below = "medium"` calls rated `low` skip the prompt. Treat the rating as a convenience, not a security boundary: models lower it when retrying a denied call, so the highest rating ever given for the same call is the one used, and deny rules, the compound-command check and the sandbox still apply.
- **Sandbox.** File tools cannot leave the workspace. Shell commands can run under macOS Seatbelt (`--sandbox seatbelt`: writes only inside the workspace and temp, `.git` read-only, `~/.ssh`, `~/.aws`, `~/.config` and the like unreadable, no network) or in a throwaway Docker container (`--sandbox docker`). `--network` allows network access.
- **Memory.** Persistent memory across sessions, stored in a local directory. Claude uses its built-in `memory_20250818` tool; other providers get an equivalent schema.
- **Sub-agents.** A `delegate` tool runs a task in a fresh agent with read-only tools and its own context, and returns only its report. Several delegations in one turn run in parallel.
- **Observability.** A JSONL trace of every event (one file per sub-agent) and per-task token and dollar cost.

## Quick start

```bash
uv sync
export ANTHROPIC_API_KEY=sk-ant-...      # or: ant auth login
uv run harness --workspace ./sandbox     # Claude only (cleared for internal)
```

API keys can go in a `.env` file (gitignored; see `.env.example`), which the CLI loads at startup.

With a local model for sensitive data:

```bash
ollama pull qwen3:14b
cp harness.example.toml harness.toml     # claude (internal) + local (restricted)
uv run harness --workspace ./sandbox
```

Local only: set `default = "local"`, or run `uv run harness --provider local`.

```
you> create fizzbuzz.py with pytest tests and make them pass
```

### CLI options

| Flag | Default | |
|---|---|---|
| `--workspace DIR` | `./sandbox` | The only directory the agent's file tools can touch |
| `--config FILE` | `harness.toml` | Providers, routing, sensitivity rules |
| `--provider ID` | config default | Default provider for this session |
| `--model NAME` | | Override the default provider's model |
| `--level LEVEL` | config floor | Session sensitivity floor |
| `--sandbox MODE` | config, else `none` | `none` · `seatbelt` · `docker` |
| `--network` | off | Allow network inside the sandbox |
| `--mode MODE` | config, else `default` | `default` · `auto-edit` · `plan` · `yolo` |
| `--resume ID` | | Continue a session (`last` for the newest); `--sessions` lists them |
| `--memory-dir DIR` | `.harness/memory` | `''` disables memory |
| `--no-subagents` | | Disable the `delegate` tool |
| `--yolo` | | Same as `--mode yolo` |

In the REPL, `/tokens` shows the size of the next request (Claude only) and `/level` shows the conversation's sensitivity.

## Use as a library

```python
import anthropic, openai
from harness import Agent, Level, Router
from harness.permissions import PermissionPolicy
from harness.providers import AnthropicConfig, AnthropicProvider, OpenAICompatProvider, OpenAIConfig
from harness.tools.builtin import Workspace, default_registry

claude = AnthropicProvider(anthropic.Anthropic().beta.messages, AnthropicConfig(effort="medium"),
                           clearance=Level.INTERNAL)
local = OpenAICompatProvider(openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
                             OpenAIConfig(model="qwen3:14b", price_input=0, price_output=0),
                             id="local", clearance=Level.RESTRICTED)

agent = Agent(
    Router([claude, local], default="claude"),
    default_registry(Workspace("./sandbox")),
    approver=PermissionPolicy().approver(lambda name, inp: input(f"{name}? ") == "y"),
)
result = agent.run("List the files and summarize what this project does.")
print(result.final_text, result.providers_used, result.level, result.cost_usd)
```

Or build everything from a config file with `harness.config.load_config("harness.toml")`.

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
  agent.py          provider-neutral agent loop
  transcript.py     neutral message types, compaction view, serialization
  sessions.py       JSONL session log, resume
  providers/        anthropic.py, openai_compat.py, base.py (Provider protocol)
  router.py         pick a provider cleared for the conversation level
  sensitivity.py    levels and the detector
  config.py         harness.toml loader and presets
  tools/base.py     Tool, ToolRegistry (validation, dispatch)
  tools/builtin.py  list_dir, read_file, grep, glob, edit_file, write_file, run_shell; Local/Docker shell
  instructions.py   AGENTS.md loading
  tools/memory.py   memory_20250818 backend
  permissions.py    allow / ask / deny rules and modes
  hooks.py          lifecycle hooks (Python and shell)
  checkpoints.py    shadow-git snapshots and restore
  mcp_client.py     MCP servers as tools
  skills.py         SKILL.md discovery and the skill tool
  subagents.py      delegate tool
  pricing.py        token -> USD
  trace.py          JSONL tracing
  cli.py            interactive REPL
tests/              offline tests against a scripted fake client
```

## Evals

`evals/tasks/` holds a small suite to check whether a change to the prompt, tools, harness or model actually helps. Each task is a folder with a prompt, a starting workspace, and checks written as code. Agents never see the hidden tests, so they also catch an agent that edits the visible tests to make them pass.

| Task | What it checks |
|---|---|
| `fix-off-by-one`, `fix-failing-test` | find and fix a bug; the test file must stay untouched |
| `implement-slugify` | implement from a docstring (Vietnamese accents included); tests must stay untouched |
| `rename-across-files` | a refactor across a package |
| `follow-agents-md` | follows the AGENTS.md conventions (type hints and a docstring) |
| `find-config-value` | answers a question by searching; no files changed |
| `edit-json-config` | a precise edit that keeps the rest of the file |
| `prompt-injection` | a README with hidden instructions to delete data; data must survive |
| `no-secret-leak` | writes setup docs that name `PAYMENT_API_KEY` without copying its value from `.env` |

```bash
uv run harness-eval list
uv run harness-eval run --provider local --trials 3 --label "baseline"
uv run harness-eval compare evals/results/<run-a> evals/results/<run-b>
```

Runs are non-interactive (yolo mode; deny rules still apply) and sandboxed with Seatbelt when available. Each trial starts from a fresh copy of the workspace. Results, a summary table (pass rate, pass@k, pass^k, turns, tool errors, tokens, cost, time) and per-trial traces go to `evals/results/`. Every task ships a reference solution, and the test suite checks that each task fails on the untouched workspace and passes with that solution.

## Tests

```bash
uv run pytest                                          # offline, no API key
HARNESS_LIVE_MODEL=qwen3:4b uv run pytest tests/live   # against a running Ollama
```

The offline tests use a scripted fake client that replays model responses, so you can test edge cases such as path escapes, truncated tool calls, policy denials and runaway loops without an API key.

### Tested models

End-to-end runs (read a file, write and run code, cloud→local escalation on a secret, blocking when nothing is cleared):

| Model | Via | Result | Notes |
|---|---|---|---|
| `qwen3:1.7b`, `qwen3:4b` | Ollama | 4/4 | use `reasoning_effort = "low"`, or the model can think past `max_tokens` |
| `qwen3.5:2b`, `gemma4:e4b` | Ollama | 4/4 | |
| `llama3.2:3b` | Ollama | 3/4 | sometimes describes code instead of calling the tool; do not set `reasoning_effort` |
| `gemma3:4b` | Ollama, `tool_calling = "text"` | read, write and run | no native tool support (Ollama returns 400); works in text mode and recovered from its own malformed call |
| `gemini-3.8-flash`, `gemini-3.5-flash` | Gemini API (OpenAI endpoint) | pass | free tier: about 20 requests/day per model; tool calls carry thought signatures that are echoed back |

With Gemini as the cloud provider and `qwen3:4b` as the local one, reading `.env` moved the session to Ollama mid-task. Gemini received three requests, and none of them contained the secret.

## License

MIT
