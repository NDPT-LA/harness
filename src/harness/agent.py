"""The agent loop - the heart of the harness.

    user task
       |
       v
  +-> call model (system + tools + messages)
  |      |
  |      +-- stop_reason == end_turn    -> done
  |      +-- stop_reason == max_tokens  -> stop (truncated; never run half-written tools)
  |      +-- stop_reason == refusal     -> stop
  |      +-- stop_reason == pause_turn  -> append, call again
  |      +-- stop_reason == tool_use    -> approve + run every tool_use block,
  |                                        send ALL results in ONE user message
  +------+

Invariants this loop keeps:
1. Append the assistant's full `response.content`, not just its text. Thinking
   blocks and tool_use blocks must go back unchanged.
2. History is append-only. Never edit earlier messages: it breaks the prompt
   cache and invalidates preserved thinking.
3. Every tool_use gets exactly one tool_result with the matching id, even when
   the tool failed or the user denied it (`is_error: True`).
4. The loop is bounded (`max_turns`) so a confused model cannot spin forever.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from harness.tools.base import ToolRegistry
from harness.trace import Trace

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_SYSTEM = (
    "You are a careful software agent working inside a sandboxed workspace. "
    "Use the tools to inspect before you change anything. Keep changes minimal, "
    "verify your work (e.g. run the tests) and finish with a short summary of what you did. "
    "If a memory tool is available, view /memories when you start a task and save durable "
    "facts worth knowing next time (user preferences, project conventions, lessons from "
    "mistakes) - not transient task details."
)

# Approver: (tool_name, tool_input) -> True to allow, False to deny, or a
# string to deny with that reason (shown to the model).
Approver = Callable[[str, dict[str, Any]], "bool | str"]


def allow_all(_name: str, _input: dict[str, Any]) -> bool:
    return True


class MessagesClient(Protocol):
    """The slice of `anthropic.Anthropic().beta.messages` the loop uses.

    Tests pass a fake with the same `create(**kwargs)` shape, so the whole loop
    runs offline without an API key.
    """

    def create(self, **kwargs: Any) -> Any: ...


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    system: str = DEFAULT_SYSTEM
    max_tokens: int = 64_000  # high is fine when streaming; non-streaming: keep ~16K
    effort: str = "high"  # low | medium | high | xhigh | max (Opus 5.5 defaults to medium)
    max_turns: int = 30
    # Server-side refusal fallback: if the model declines, the API re-runs the
    # request on a fallback model it picks by refusal category.
    use_fallbacks: bool = True
    # Stream tokens as they are generated instead of waiting for the
    # whole response. Needed for long outputs (avoids HTTP timeouts) and UX.
    stream: bool = True
    # Show a readable summary of the model's reasoning ("summarized") or not ("omitted").
    thinking_display: str = "summarized"
    json_retries: int = 2
    # Context management (both run server-side, history stays append-only).
    # Compaction: when input reaches N tokens, the API summarizes older turns
    # into a `compaction` block. None disables.
    compaction_trigger: int | None = 150_000
    # Context editing: when input reaches N tokens, clear old tool results
    # (keep the most recent `keep_tool_uses`). None disables.
    clear_tool_results_trigger: int | None = None
    keep_tool_uses: int = 5


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0

    def add(self, u: Any) -> None:
        if u is None:
            return
        self.input_tokens += getattr(u, "input_tokens", 0) or 0
        self.output_tokens += getattr(u, "output_tokens", 0) or 0
        self.cache_read_input_tokens += getattr(u, "cache_read_input_tokens", 0) or 0
        self.cache_creation_input_tokens += getattr(u, "cache_creation_input_tokens", 0) or 0


@dataclass
class RunResult:
    final_text: str
    stop_reason: str
    turns: int
    usage: Usage
    messages: list[dict[str, Any]] = field(default_factory=list)


class Agent:
    def __init__(
        self,
        client: MessagesClient,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        approver: Approver = allow_all,
        trace: Trace | None = None,
        on_text: Callable[[str], None] | None = None,
        on_delta: Callable[[str, str], None] | None = None,
        on_tool: Callable[[str, dict[str, Any], str, bool], None] | None = None,
    ):
        self.client = client
        self.tools = tools
        self.config = config or AgentConfig()
        self.approver = approver
        self.trace = trace or Trace(None)
        self.on_text = on_text
        # on_delta(kind, chunk): kind is "text" or "thinking"; called per streamed chunk.
        self.on_delta = on_delta
        # on_tool(name, input, result, is_error): called after each tool call.
        self.on_tool = on_tool
        self.messages: list[dict[str, Any]] = []

    # -- request building -------------------------------------------------
    def _request(self) -> dict[str, Any]:
        cfg = self.config
        req: dict[str, Any] = {
            "model": cfg.model,
            "max_tokens": cfg.max_tokens,
            "system": cfg.system,
            "tools": self._tool_definitions(),
            "messages": self.messages,
            "thinking": {"type": "adaptive", "display": cfg.thinking_display},
            "output_config": {"effort": cfg.effort},
            # Auto prompt caching: caches the longest stable prefix each turn.
            "cache_control": {"type": "ephemeral"},
        }
        betas: list[str] = []
        if cfg.use_fallbacks:
            betas.append("server-side-fallback-2026-07-01")
            req["fallbacks"] = "default"
        edits = self._context_edits()
        if edits:
            req["context_management"] = {"edits": edits}
            if any(e["type"] == "clear_tool_uses_20250919" for e in edits):
                betas.append("context-management-2025-06-27")
            if any(e["type"] == "compact_20260112" for e in edits):
                betas.append("compact-2026-01-12")
        if betas:
            req["betas"] = betas
        return req

    def _context_edits(self) -> list[dict[str, Any]]:
        cfg = self.config
        edits: list[dict[str, Any]] = []
        if cfg.clear_tool_results_trigger:
            edits.append({
                "type": "clear_tool_uses_20250919",
                "trigger": {"type": "input_tokens", "value": cfg.clear_tool_results_trigger},
                "keep": {"type": "tool_uses", "value": cfg.keep_tool_uses},
            })
        if cfg.compaction_trigger:
            edits.append({
                "type": "compact_20260112",
                "trigger": {"type": "input_tokens", "value": cfg.compaction_trigger},
            })
        return edits

    def count_context_tokens(self) -> int:
        """How many input tokens the next request would cost (free endpoint)."""
        req = self._request()
        keep = ("model", "system", "tools", "messages", "thinking", "betas", "context_management")
        result = self.client.count_tokens(**{k: v for k, v in req.items() if k in keep})
        return result.input_tokens

    def _tool_definitions(self) -> list[dict[str, Any]]:
        defs = self.tools.definitions()
        if self.config.stream:
            # Eager input streaming: tool input JSON streams as it is generated
            # instead of being buffered + validated server-side. The price: we
            # must validate it ourselves - which ToolRegistry.run already does.
            # Not valid on Anthropic-defined tools (they carry a `type`).
            defs = [d if "type" in d else {**d, "eager_input_streaming": True} for d in defs]
        return defs

    # -- model call -------------------------------------------------------
    def _call_model(self) -> Any:
        if not self.config.stream:
            return self.client.create(**self._request())
        attempts = 0
        while True:
            try:
                with self.client.stream(**self._request()) as stream:
                    for event in stream:
                        if event.type == "content_block_delta" and self.on_delta:
                            if event.delta.type == "text_delta":
                                self.on_delta("text", event.delta.text)
                            elif event.delta.type == "thinking_delta":
                                self.on_delta("thinking", event.delta.thinking)
                    return stream.get_final_message()
            except ValueError:
                # The SDK could not parse a streamed tool input at all. The
                # tool_use block never completed, so there is no id to answer:
                # re-issue the same turn (bounded). API errors are not
                # ValueError and propagate untouched.
                attempts += 1
                self.trace.log("json_retry", attempt=attempts)
                if attempts > self.config.json_retries:
                    raise

    # -- tool execution ---------------------------------------------------
    def _run_tools(self, content: list[Any]) -> list[dict[str, Any]]:
        calls = [b for b in content if getattr(b, "type", None) == "tool_use"]

        # 1. Approvals, one at a time and in order (they may prompt a human).
        outcomes: dict[str, tuple[str, bool]] = {}
        approved: list[Any] = []
        for block in calls:
            tool = self.tools.get(block.name)
            self.trace.log("tool_call", name=block.name, input=block.input)
            verdict = self.approver(block.name, block.input) if tool and tool.requires_approval else True
            if verdict is True:
                approved.append(block)
            else:
                reason = verdict if isinstance(verdict, str) else (
                    "The user denied this tool call. Ask or try another approach.")
                outcomes[block.id] = (reason, True)
                self.trace.log("denied", name=block.name, reason=reason)

        # 2. Execute. Parallel-safe tools (e.g. sub-agents) run concurrently;
        #    everything else runs sequentially, in the order the model asked.
        def execute(block: Any) -> None:
            outcome = self.tools.run(block.name, block.input)
            outcomes[block.id] = (outcome.content, outcome.is_error)

        parallel = [b for b in approved if getattr(self.tools.get(b.name), "parallel_safe", False)]
        for block in approved:
            if block not in parallel:
                execute(block)
        if len(parallel) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(parallel))) as pool:
                list(pool.map(execute, parallel))
        elif parallel:
            execute(parallel[0])

        # 3. One tool_result per tool_use, in the original order, in ONE message.
        results = []
        for block in calls:
            text, is_error = outcomes[block.id]
            self.trace.log("tool_result", name=block.name, is_error=is_error, content=text)
            if self.on_tool:
                self.on_tool(block.name, block.input, text, is_error)
            result = {"type": "tool_result", "tool_use_id": block.id, "content": text}
            if is_error:
                result["is_error"] = True
            results.append(result)
        return results

    # -- the loop ---------------------------------------------------------
    def run(self, task: str) -> RunResult:
        """Run one user task to completion. Call again to continue the conversation."""
        self.messages.append({"role": "user", "content": task})
        self.trace.log("user", content=task)
        usage = Usage()
        response = None
        turns = 0

        while turns < self.config.max_turns:
            turns += 1
            response = self._call_model()
            usage.add(getattr(response, "usage", None))
            self.messages.append({"role": "assistant", "content": response.content})
            text = _text_of(response.content)
            self.trace.log("assistant", stop_reason=response.stop_reason, text=text)
            if text and self.on_text:
                self.on_text(text)

            if response.stop_reason == "tool_use":
                self.messages.append({"role": "user", "content": self._run_tools(response.content)})
                continue
            if response.stop_reason in ("pause_turn", "compaction"):
                # Server paused (long server tool, or compaction with
                # pause_after_compaction). Its content is appended; resend.
                continue
            # end_turn, max_tokens, refusal, stop_sequence: the turn is over.
            # On max_tokens/refusal any tool_use block may be cut off, so we do
            # not execute it. The dangling tool_use must not stay unanswered
            # in history, so close it out with error results.
            pending = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if pending:
                self.messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": b.id, "is_error": True,
                     "content": f"Not executed: turn ended with stop_reason={response.stop_reason}."}
                    for b in pending
                ]})
            break
        else:
            self.trace.log("max_turns_reached", turns=turns)
            return RunResult(_text_of(response.content) if response else "", "max_turns", turns, usage,
                             self.messages)

        assert response is not None
        return RunResult(_text_of(response.content), response.stop_reason, turns, usage, self.messages)


def _text_of(content: list[Any]) -> str:
    return "\n".join(b.text for b in content if getattr(b, "type", None) == "text").strip()
