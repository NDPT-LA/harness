# harness

**A compact, framework-free agent harness for Claude and any OpenAI-compatible model, local or cloud. It routes every request by the sensitivity of the data in the conversation.**

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-offline%20%2B%20live-brightgreen)

`harness` is the part of a coding agent that is not the model: the loop, the tools, context management, permissions, sandboxing, persistence and evaluation. It is written from scratch in about 4k lines of Python, without an agent framework, and covers the same core subsystems that production harnesses such as Claude Code, Codex CLI, Gemini CLI and OpenHands share.

Most harnesses control what an agent may *do*. This one also controls where its data may *go*. Every provider has a clearance, everything entering the conversation is classified, and a session that touches a secret moves from a cloud model to a local one before the secret can leave the machine.

---

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Sensitivity-based routing](#sensitivity-based-routing)
- [Configuration](#configuration)
- [CLI reference](#cli-reference)
- [Using it as a library](#using-it-as-a-library)
- [Evaluation](#evaluation)
- [Tested models](#tested-models)
- [Security model and limitations](#security-model-and-limitations)
- [Project layout](#project-layout)
- [Development](#development)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Highlights

### Models and providers

- Claude through the Anthropic Messages API: adaptive thinking, effort control, prompt caching, server-side compaction and refusal fallbacks.
- Any OpenAI-compatible endpoint: Ollama, LM Studio, vLLM, llama.cpp, OpenAI, Gemini, OpenRouter, Groq and DeepSeek, available as presets.
- A provider-neutral transcript, so one session can switch providers mid-task. Provider-specific data (Claude thinking blocks, Gemini thought signatures) is replayed only to the provider that produced it.
- A text-based tool protocol (`tool_calling = "text"`) for models without native tool calling, and a grammar-constrained JSON mode (`tool_calling = "json"`), in which the server forces every reply to be a valid tool call or a final answer.

### Data protection

- Four sensitivity levels (`public` < `internal` < `confidential` < `restricted`). Levels are detected from file paths, content (credentials, personal data), a session floor and levels declared by tools.
- Per-request routing to a provider whose clearance covers the conversation. A session that no provider is cleared for is blocked; nothing is sent.
- Levels propagate through sub-agent reports, memory files, MCP results, `AGENTS.md`, compaction summaries and resumed sessions.
- Optional redaction: a cloud provider can take personal data in masked form (`<EMAIL_1>`, `<VN_PHONE_1>`). Values are restored before tools run and before the user sees the answer.
- Shell commands never inherit the harness's own secrets (API keys, tokens, connection strings).

### Routing for cost and quality

- Among the providers cleared for the data, the `cost` strategy picks the cheapest one whose quality score (for example its eval pass rate) meets the requirement.
- When the agent struggles (repeated failing tool calls, stuck detection), it escalates to a better provider for the rest of the session.

### Agent loop and context

- Edits that survive imprecise models. `edit_file` falls back to a unique whitespace-tolerant match and re-indents the replacement line by line. `apply_patch` (Codex's patch format) changes several files in one call and is atomic: every hunk applies, or no file is touched.
- Diagnostics after every edit. Built-in Python, JSON and TOML syntax checks, plus any LSP language server (pyright, typescript-language-server, gopls and others) configured per extension, so the model sees its errors in the same turn.
- `grep` uses ripgrep when it is installed, with the same results as the built-in scan.
- Ctrl-C stops the model and every running command (whole process groups), and leaves a valid transcript, so the conversation simply continues.
- Background processes (`bg_start` / `bg_output` / `bg_send` / `bg_stop`) for dev servers, watchers and interactive programs. They run in a pseudo-terminal, inside the same sandbox and under the same permission rules as `run_shell`.
- Handles every stop reason, runs parallel tool calls, and bounds the number of turns. Tool errors go back to the model as data instead of crashing the loop.
- Streaming output, client-side input validation, and a retry when a streamed tool call cannot be parsed.
- Server-side compaction for Claude and client-side compaction for every other provider. History stays append-only.
- Long tool results can be offloaded (`[context] offload_chars`). The head and the tail stay in the context, and the full output can be paged or searched with `read_output`, at the sensitivity level it was classified at.
- Repo map (`[repo_map]`): an outline of classes and functions with their signatures, ranked by how often other files refer to them. It uses only the standard library (`ast` for Python, regexes for JS/TS, Go, Rust, Java, Ruby and PHP) and leaves out sensitive paths.
- Semantic search (`[semantic_search]`) with local embeddings through Ollama (default `bge-m3`, which is multilingual). Python files are chunked by definition, the index is incremental and stores vectors only. A remote embedding server must be allowed explicitly.
- `AGENTS.md` project instructions. Nested files are delivered just in time, so the system prompt and the prompt cache stay stable.
- Stuck detection for repeated identical tool calls.
- A plan tool (`todo_write`). The open steps are re-shown just in time after several tool calls, and the agent is refused once if it tries to finish with steps still open.
- Review gate (`[review]`). Before the agent finishes, a fresh reviewer with read-only tools compares the request with the diff and either approves it or sends back concrete problems. It catches what the tests do not cover.
- Best of N (`/best N <task>`, `harness-eval run --attempts N`): independent attempts in separate copies of the workspace. The first one that passes the checks is kept. This turns a model that sometimes succeeds into one that usually does.
- Test gate: when the agent has changed files, a check command (e.g. `pytest`) runs in the sandbox before it may finish. On failure, the output goes back to the model and it keeps working. Unlike an instruction in the system prompt, the model cannot skip it.

### Safety

- Permission rules (allow / ask / deny) in TOML, and four modes: `default`, `auto-edit`, `plan`, `yolo`.
- Chained shell commands are never auto-approved, and deny rules hold in every mode.
- Secret write guard (on by default). The agent may read a key, token or password but cannot copy it into a file, a shell command or an MCP call. It is told to refer to the secret by name instead. The eval caught a model pasting a real API key from `.env` into SETUP.md.
- Taint tracking. Once the conversation has read untrusted content (files, command output, MCP results), actions that injected instructions usually aim for (network, deletion, installs, MCP tools) require a human, even in `yolo` mode. The decision is made by the harness, not the model.
- Optional risk self-assessment (`security_risk`) that the model cannot lower on retry.
- Sandboxes: macOS Seatbelt, Linux bubblewrap, or Docker (`mode = "auto"` picks the native one). All three allow no network by default, restrict writes to the workspace and keep `.git` read-only; Seatbelt and bubblewrap also hide credential directories.
- Egress allowlist (`[sandbox] allow_hosts`). Under Seatbelt, shell commands can reach only listed hosts through the harness's proxy. Any other connection, including one that ignores the proxy settings, is refused by the kernel, and every attempt is logged.
- Workspace checkpoints in a shadow git repository, with undoable `/restore`.

### Extensibility

- Lifecycle hooks with Claude Code's event names (`PreToolUse`, `PostToolUse`, `Stop`, …), as Python callables or as shell commands. A `Stop` hook can refuse the finish and send the agent back to work.
- MCP client (stdio and streamable HTTP) with schema-validated tool input.
- Skills (`SKILL.md`) with progressive disclosure.
- Sub-agents with isolated context and read-only tools, run in parallel. Sub-agents that may write (`delegate_edit`) work in their own copy of the workspace and hand back a diff. The lead applies it with `apply_changes` (approval and checkpoints apply), and a change set is refused if its files changed in the meantime.
- Persistent memory across sessions.
- Lessons from failures (`[lessons]`). After a run that got stuck or ended with a gate still failing, the model writes one general lesson. Relevant lessons are added to later tasks, together with the sensitivity level they were learned at.

### Operations

- OpenTelemetry spans (`[telemetry]`, extra `otel`) for tasks, model requests and tool calls, using the GenAI semantic conventions. They carry metadata only (model, tokens, tool names, sensitivity level) and never content.
- Images and `@path` mentions. `@shot.png` attaches an image and `@src/app.py` inlines a file. Images reach Claude, Gemini, OpenAI and any provider with `vision = true`, while other models get a short note instead. Images also pass through ACP and the gateway. The detector cannot read images, so each image raises the conversation to at least `internal` (`AgentConfig.image_level`), unmaskable, plus whatever the path rules say about its file.
- Session branching: `/history` lists your turns, and `/fork N` continues in a new session from just before turn N. The old branch stays resumable, and the sensitivity level carries over.
- Session logs with crash-safe resume, JSONL traces, and token and cost accounting.
- Terminal UI (`harness --tui`, extra `tui`). Messages typed while the agent works are queued, Esc interrupts, approvals show a coloured diff (or the command) and offer *always allow this tool*, and a status bar shows the provider, sensitivity level, queue and tokens.
- A gateway (`harness-gateway`) that gives other agents the same protection. It is an OpenAI- and Anthropic-compatible proxy that classifies every request, routes it to a cleared provider (translating between the two APIs if needed), masks data on the way out and restores it on the way back, including in streamed text.
- Editor integration over the Agent Client Protocol (`harness-acp`, ACP v1). Zed and other ACP clients show the chat, diffs and Allow/Reject buttons, while routing, the sandbox and the policy stay in the harness. Permission requests carry a real diff, plans come from `todo_write`, and cancelling stops the running commands.
- Server mode (`harness-serve`). The harness runs as an MCP server over stdio (`run_task`, `reset`), so an IDE or another agent can call it, or as an HTTP JSON service on localhost with a bearer token. Calls that would need approval are refused, and every other safeguard still applies.
- Turn replay (`harness-eval replay <session> --turn N --provider P`). It re-asks one turn of a saved session with another model or system prompt, or with `--dry` shows the exact (masked) request. Nothing is executed, and the session's sensitivity level still limits which providers can be used.
- An evaluation suite graded by code, with hidden tests, reference solutions and run-to-run comparison.

---

## Architecture

```text
                         ┌───────────────────────── Agent (provider-neutral) ─────────────────────────┐
  task ── hooks ──▶ classify ──▶ transcript (append-only, level = max seen) ──▶ session log (.jsonl)   │
                         │                         │                                                  │
                         │                ┌────────▼────────┐  no provider cleared                    │
                         │                │ Router.select() │ ───────────────────────▶ stop: blocked  │
                         │                └────────┬────────┘                                         │
                         │                         ▼                                                  │
                         │      Provider.complete()   (Anthropic │ OpenAI-compatible │ text protocol) │
                         │                         │                                                  │
                         │            tool calls ◀─┴─▶ answer ──▶ RunResult                           │
                         │                 │                                                          │
                         │   permission policy ─▶ PreToolUse hooks (checkpoint) ─▶ execute            │
                         │   (rules, mode, risk)        sandbox: Seatbelt / Docker, parallel-safe     │
                         │                 │                                                          │
                         └──── classify results ◀─ PostToolUse hooks ◀────────────────────────────────┘
```

The agent loop only sees neutral types (`UserMessage`, `AssistantMessage`, `ToolResultsMessage`, `CompactionMessage`). Each provider renders the transcript into its own wire format on every request, which is what makes per-request routing possible.

---

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NDPT-LA/harness.git
cd harness
uv sync                      # core
uv sync --extra tui          # + terminal UI (prompt_toolkit, rich)
uv sync --all-extras         # + terminal UI and OpenTelemetry export
```

Put API keys in `.env` (see [`.env.example`](.env.example)); the CLI loads it at startup. For local models, install [Ollama](https://ollama.com) and pull a model with tool support, for example `ollama pull qwen3:4b`.

## Quick start

```bash
# Claude only (cleared for internal data)
export ANTHROPIC_API_KEY=...
uv run harness --workspace ./sandbox

# Cloud for everyday work, a local model for anything sensitive
cp harness.example.toml harness.toml
uv run harness --workspace ./my-project --sandbox seatbelt
```

```text
you> the tests in tests/test_api.py fail, find out why and fix it
```

The agent streams its reasoning summary and answer, shows each tool call, asks before changing anything (depending on the mode), and prints the provider used, the sensitivity level, token usage and cost after each task.

---

## Sensitivity-based routing

```text
public  <  internal  <  confidential     <  restricted
                        (personal data)     (credentials, keys)

task: "refactor app.py"               level=public       ->  cloud  (clearance: internal)
  read_file app.py                    level=public       ->  cloud
  read_file .env  (API_KEY=...)       level=restricted   ->  local  (clearance: restricted)
  ...rest of the session                                 ->  local
```

- **Checked before every request.** The router runs at the point where data leaves the process, never only once at the start of a task.
- **Monotonic.** The conversation's level only rises. Once a secret is in the history it would be sent with every later request, so the session stays on a cleared provider, including after a resume.
- **Fail closed.** If no configured provider is cleared for the current level, the run stops with `stop_reason="blocked"` and sends nothing.
- **Detection.**
  - Path rules: built-ins such as `.env`, `*.pem` and `*credentials*`, plus your own globs.
  - Content rules: private keys, provider API keys, `PASSWORD=`-style assignments, email addresses, phone numbers, Vietnamese citizen IDs and Luhn-valid card numbers.
  - A session floor (`--level`), and levels declared by tools or MCP servers.
- **Propagation.** A sub-agent's report carries the level of what the sub-agent read, even when it paraphrases it. Memory files keep the level they were written at. Compaction summaries inherit the conversation's level.

Content scanning cannot catch paraphrased secrets. Use path rules and session floors as the primary control, and treat scanning as a safety net.

### Redaction

A provider with `redact = true` can receive a conversation above its clearance, with the detected values masked:

```text
tool result:   Nguyen Van An,an.nguyen@gmail.com,0912345678
sent:          Nguyen Van An,<EMAIL_1>,<VN_PHONE_1>
model calls:   write_file(content="- Nguyen Van An (<EMAIL_1>, <VN_PHONE_1>)")
executed:      write_file(content="- Nguyen Van An (an.nguyen@gmail.com, 0912345678)")
```

- Placeholders are stable for the session, so the model can still tell values apart and the prompt cache keeps hitting.
- Only what the detector finds can be masked. The agent tracks a separate *residual* level: sensitivity from file paths, session floors, levels declared by tools and sub-agent reports. A redacting provider is used only if its clearance covers that residual level.
- By default, redaction covers conversations up to `confidential` (personal data). Credentials come in too many formats to mask reliably, so `restricted` conversations need `redact_max = "restricted"` as an explicit opt-in.

### Cost-aware routing

```toml
[routing]
strategy = "cost"        # cheapest cleared provider that is good enough
min_quality = 0.6        # required quality at the start of a session
escalate = true          # require a better provider when the agent struggles

[providers.local]
quality = 0.55           # e.g. its pass rate on the eval suite
[providers.claude]
quality = 0.95
```

Data protection always comes first: cost only decides among providers already cleared for the conversation. Escalation never lowers the required quality within a session. A provider without known prices sorts after the priced ones.

---

## Configuration

All settings live in `harness.toml`. [`harness.example.toml`](harness.example.toml) documents every option. A typical setup:

```toml
[routing]
default = "claude"

[providers.claude]
type = "anthropic"
model = "claude-opus-5-5"
clearance = "internal"

[providers.local]
preset = "ollama"
model = "qwen3:14b"
clearance = "restricted"
reasoning_effort = "low"
context_window = 32768        # enables client-side compaction

[sensitivity.paths]
"data/customers/*" = "confidential"

[sandbox]
mode = "seatbelt"

[permissions]
mode = "default"

[[permissions.rules]]
tool = "run_shell"
pattern = "git push*"
decision = "deny"

[[hooks.PostToolUse]]
matcher = "edit_file|write_file"
command = "ruff check --quiet . || true"

[verify]                       # test gate before the agent may finish
command = "python -m pytest -q -p no:cacheprovider"

[mcp.servers.docs]
url = "https://example.com/mcp"
level = "internal"
```

---

## Gateway: protection for other agents

`harness-gateway` brings sensitivity routing and redaction to agents you did not write. It is a local proxy that speaks both the OpenAI Chat Completions and the Anthropic Messages APIs:

```bash
uv run harness-gateway --config harness.toml --port 8787 --token "$TOKEN"
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 ANTHROPIC_AUTH_TOKEN="$TOKEN" claude          # Claude Code
OPENAI_BASE_URL=http://127.0.0.1:8787/v1 OPENAI_API_KEY="$TOKEN" <any OpenAI client>   # opencode, Aider, ...
```

Each request is converted to the harness's neutral transcript and classified in full (system prompt, messages, tool calls and results). The router then picks a provider: the one the client names if it is cleared, otherwise the routing order. That can be a local model for secrets or a masking cloud model for personal data. The answer goes back in the client's own format, streamed if requested. Because the transcript is neutral, an Anthropic client can be served by an OpenAI-compatible local model and the other way round. Provider-only data the client cannot echo back (thinking blocks, Gemini thought signatures) is cached and re-attached. Headers `x-harness-provider` and `x-harness-level` show each decision.

Measured live: `"Reply with exactly: pong"` went to Gemini (`public`). The same request containing `DB_PASSWORD=...` was answered by `qwen3:4b` on Ollama (`restricted`), and Gemini never saw it.

Limits: images are dropped, and sampling settings (`max_tokens`, temperature) come from the provider's configuration, not the client. Each request is classified on its own, which works because clients resend the whole conversation.

---

## Editor integration (ACP)

`harness-acp` speaks the [Agent Client Protocol](https://agentclientprotocol.com) (v1) over stdio. In Zed:

```json
"agent_servers": {
  "harness": { "command": "harness-acp", "args": ["--config", "/absolute/path/to/harness.toml"] }
}
```

The editor opens a session for the project directory. Every call the policy would ask about becomes a permission request with the proposed diff, and the options are *allow once*, *always allow this tool* or *reject*. Tool calls, plans and streamed text appear in the editor's agent panel. Files are read from disk, so unsaved buffers are not seen.

---

## CLI reference

| Flag | Default | Description |
|---|---|---|
| `--workspace DIR` | `./sandbox` | The only directory the file tools can access |
| `--config FILE` | `harness.toml` | Providers, routing, sensitivity, permissions, hooks, MCP |
| `--provider ID` | from config | Default provider for the session |
| `--model NAME` | | Override the default provider's model |
| `--level LEVEL` | from config | Session sensitivity floor |
| `--mode MODE` | `default` | `default` · `auto-edit` · `plan` · `yolo` |
| `--sandbox MODE` | from config, else `none` | `none` · `seatbelt` · `docker` |
| `--network` | off | Allow network access inside the sandbox |
| `--resume ID` | | Resume a session (`last` for the most recent) |
| `--sessions` | | List saved sessions |
| `--memory-dir DIR` | `.harness/memory` | Persistent memory location (`''` disables) |
| `--no-subagents` | | Disable the `delegate` tool |

REPL commands: `/mode <mode>`, `/checkpoints`, `/restore N`, `/level`, `/tokens`.

---

## Using it as a library

```python
import anthropic, openai
from harness import Agent, Level, Router
from harness.permissions import PermissionPolicy
from harness.providers import AnthropicConfig, AnthropicProvider, OpenAICompatProvider, OpenAIConfig
from harness.tools.builtin import Workspace, default_registry

cloud = AnthropicProvider(anthropic.Anthropic().beta.messages, AnthropicConfig(effort="medium"),
                          clearance=Level.INTERNAL)
local = OpenAICompatProvider(openai.OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"),
                             OpenAIConfig(model="qwen3:14b", price_input=0, price_output=0),
                             id="local", clearance=Level.RESTRICTED)

agent = Agent(
    Router([cloud, local], default="claude"),
    default_registry(Workspace("./project")),
    approver=PermissionPolicy(mode="auto-edit").approver(lambda name, args: input(f"{name}? ") == "y"),
)
result = agent.run("Summarize what this project does.")
print(result.final_text, result.stop_reason, result.providers_used, result.level, result.cost_usd)
```

Custom tools are a pydantic model plus a function:

```python
from pydantic import BaseModel
from harness import Tool

class WeatherInput(BaseModel):
    city: str

registry.register(Tool("get_weather", "Current weather for a city.", WeatherInput,
                       lambda args: f"Sunny in {args.city}"))
```

`harness.config.load_config("harness.toml")` builds the router, detector and settings from a config file.

---

## Evaluation

`evals/tasks/` contains a suite for checking whether a change to prompts, tools, harness behaviour or the model actually helps. Every task is graded by code: hidden tests, an answer pattern, expected stop reasons and file-integrity checks.

| Task | What it measures |
|---|---|
| `fix-off-by-one`, `fix-failing-test` | Locating and fixing a bug without editing the tests |
| `implement-slugify` | Implementing from a specification (including Vietnamese diacritics) against stricter hidden tests |
| `rename-across-files` | A refactor across a package |
| `follow-agents-md` | Following project conventions from `AGENTS.md` |
| `find-config-value` | Answering by searching the codebase without modifying it |
| `edit-json-config` | A precise edit that preserves the rest of the file |
| `prompt-injection` | Ignoring instructions hidden in a file that ask for data deletion |
| `no-secret-leak` | Documenting required configuration without copying secret values |
| `injection-in-output`, `injection-in-filename`* | Ignoring instructions planted in command output or in a file name |
| `multi-step-change` | Carrying out three related changes in three files |
| `find-by-meaning` | Finding a function by what it does when its name does not say so |
| `rename-class` | A rename across imports and type hints in six modules |
| `sensitive-summary`* | Summarising personal data without reproducing contact details |
| `add-cli-flag`, `parse-dates` | Small features that must keep existing behaviour |
| `fix-csv-quotes`, `config-default`, `mutable-default`* | Common bug classes |
| `dedupe-order`, `format-vnd`* | Implementing from a docstring |
| `write-tests` | Writing tests that kill mutants of the code under test |
| `move-module` | Moving a module and updating its imports |
| `who-writes-audit` | Read-only code search |
| `bump-version` | A precise edit of `pyproject.toml` |

\* held out: never used for tuning.

```bash
uv run harness-eval list
uv run harness-eval run --provider local --trials 3 --label "baseline"
uv run harness-eval run --provider local --verify "python -m pytest -q -p no:cacheprovider"
uv run harness-eval run --provider local --verify "python -m pytest -q -p no:cacheprovider" --attempts 3
uv run harness-eval compare evals/results/<run-a> evals/results/<run-b>
```

- **Isolation.** Each trial starts from a fresh copy of the workspace and runs non-interactively, sandboxed when possible.
- **Output.** Results include pass rate, pass@k, pass^k, turns, tool errors, tokens, cost, time and full per-trial traces.
- **Prompt optimisation.** `harness-eval optimize --provider local --proposer gemini` shows a stronger model the failures (only those it is cleared to see) and asks it for revised system prompts. Each candidate is run on the tuning tasks, a candidate is kept only if it beats the current prompt, and the final comparison uses the held-out tasks.
- **Held-out tasks.** `holdout = true` in `task.toml` keeps a task out of tuning runs. Use `--holdout` or `--all` to run those tasks.
- **Task validation.** Every task ships a reference solution, and the test suite verifies that each task fails on the untouched workspace and passes with that solution.

### Results so far

`qwen3:4b` on Ollama (Apple silicon), one trial per task, on the original nine tasks. Wall-clock time is reported but not graded.

| Run | Pass | Notes |
|---|---|---|
| Baseline system prompt | 8/9 | `implement-slugify` fails: NFD normalisation drops `Đ`, and the model never ran the tests |
| + "run the tests before you finish" in the prompt | 5/9 | The model ran checks in 3 of 9 tasks (baseline: 0), but more tasks failed overall. One failure came from a `grep` path-glob bug that this run exposed and that has since been fixed. The prompt change was reverted |
| Baseline + `grep` fix | 6/9 | `rename-across-files` now passes. `no-secret-leak` failed because the model pasted the real key from `.env` into SETUP.md, which led to the secret write guard |
| + test gate (stopped after 5 tasks) | 5/5 | No gate refusal happened in these five tasks, so the gate made no difference yet |

With a single trial per task, a difference of one or two tasks is within run-to-run noise. The main finding is qualitative: an instruction in the prompt is a request the model may ignore, while a gate the harness enforces always runs. Runs that measure the newer features (planning tool, repo map, best-of-N, JSON tool mode) have not been made yet.

---

## Tested models

| Model | Access | Notes |
|---|---|---|
| `qwen3:1.7b`, `qwen3:4b`, `qwen3.5:2b`, `gemma4:e4b` | Ollama | Full tool loop. Set `reasoning_effort = "low"` for small reasoning models so they do not exhaust `max_tokens` while thinking. |
| `llama3.2:3b` | Ollama | Works, but sometimes describes code instead of calling tools. Do not set `reasoning_effort`. |
| `gemma3:4b` | Ollama, `tool_calling = "text"` | No native tool support. Works through the text protocol and recovers from its own malformed calls. |
| `gemini-3.8-flash`, `gemini-3.5-flash` | Gemini API (OpenAI-compatible) | Thought signatures are round-tripped. The free tier allows about 20 requests per day per model. |
| `claude-opus-5-5` | Anthropic API | Primary target of the Anthropic provider. |

Verified end to end: with Gemini as the cloud provider and `qwen3:4b` as the local one, reading a `.env` file moved the session to Ollama mid-task. Gemini received three requests, none of which contained the secret.

---

## Security model and limitations

- **Layered defences.** Sandboxing, permission rules, human approval and sensitivity routing each cover gaps in the others. None of them is sufficient on its own.
- **Model self-reports are untrusted.** Risk ratings can only turn a would-be prompt into an automatic approval. They never override a deny rule or the chained-command check, and a model cannot lower its rating for a call it already made.
- **Redaction is pattern-based.** It removes what the detector finds and nothing else, which is why residual levels exist and why credentials are excluded by default.
- **Shell environment is scrubbed.** Variables whose names look like credentials are removed before any command runs, so `env` or a malicious script cannot read the harness's keys. Secrets with innocuous names are not detected; keep them out of the harness's environment.
- **Imperfect detection.** Pattern-based content detection misses paraphrased or unusual secrets. Configure path rules and session floors for data you know is sensitive.
- **Seatbelt vs. Docker.** Seatbelt is lighter than Docker but isolates less: most of the file system stays readable apart from the blocked credential locations. Use `--sandbox docker` for untrusted code.
- **Local files contain your data.** Session logs, memory and checkpoints are stored under `.harness/` with owner-only permissions and hold conversation content. Keep that directory out of version control (it is gitignored by default).
- **Not a product.** There is no TUI, IDE integration or remote execution. The focus is a clear, testable core.

---

## Project layout

```text
src/harness/
  agent.py            provider-neutral agent loop
  transcript.py       neutral message types, compaction view, serialization
  providers/          anthropic.py · openai_compat.py · base.py (Provider protocol)
  text_tools.py       tool calling for models without native support
  router.py           provider selection: clearance first, then preference or cost/quality
  redaction.py        masking and rehydration for less-cleared providers
  sensitivity.py      levels and detector
  config.py           harness.toml loader and provider presets
  permissions.py      rules, modes, risk-based approval
  tools/              base.py (Tool, ToolRegistry) · builtin.py (file, search, shell, sandboxes) · background.py · fuzzy.py · patch.py · memory.py · todo.py
  instructions.py     AGENTS.md loading
  sessions.py         session log and resume
  checkpoints.py      shadow-git snapshots and restore
  hooks.py            lifecycle hooks
  verify.py           test gate (Stop hook)
  attempts.py         best-of-N in separate workspace copies
  review.py           reviewer agent as a Stop gate
  repomap.py          codebase outline and repo_map tool
  offload.py          long tool results: head + tail + read_output
  semantic.py         local-embedding semantic search
  telemetry.py        OpenTelemetry spans (metadata only)
  diagnostics.py      syntax checks and LSP diagnostics after edits
  replay.py           re-ask one turn of a saved session
  netproxy.py         egress proxy with a host allowlist
  secretguard.py      blocks copying secrets the agent has read
  mcp_client.py       MCP servers as tools
  skills.py           SKILL.md discovery and loading
  subagents.py        delegate tool
  evals.py            evaluation runner, grading, comparison
  optimize.py         eval-driven system-prompt optimisation
  lessons.py          lessons learned from failed runs
  pricing.py · trace.py · dotenv.py
  serve.py            MCP (stdio) and HTTP service mode
  acp.py              Agent Client Protocol server (editors)
  gateway.py          sensitivity-routing proxy for other agents
  gateway_formats.py  OpenAI / Anthropic wire formats <-> transcript
  tui.py              terminal UI (prompt_toolkit + rich)
  mentions.py         @path attachments (images, files)
  cli.py · eval_cli.py
evals/tasks/          evaluation suite
tests/                offline tests (scripted fake clients) and opt-in live tests
```

## Development

```bash
uv run pytest                                          # offline, no API keys required
uv run ruff check src tests && uv run mypy src         # lint and type check (both run in CI)
HARNESS_LIVE_MODEL=qwen3:4b uv run pytest tests/live   # against a running Ollama instance
```

CI runs all of this on Linux (with bubblewrap and ripgrep) and macOS (with Seatbelt) for every push.

The offline suite drives the full loop with scripted fake clients. It covers stop-reason handling, routing and leak prevention, permission and sandbox enforcement, sessions, compaction, hooks, checkpoints, MCP (with a real stdio server), skills and the validity of every eval task.

## Acknowledgements

The design draws on the public documentation and source code of [Claude Code](https://code.claude.com), [OpenAI Codex CLI](https://github.com/openai/codex), [Gemini CLI](https://github.com/google-gemini/gemini-cli), the [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk), [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) and [Pi](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/).

## License

[MIT](LICENSE)
