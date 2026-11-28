"""Tool use for models without native tool calling (prompt + parsing).

Like mini-swe-agent and OpenHands' NonNativeToolCallingMixin: the tool list
and a calling convention go into the system prompt, and calls are parsed out
of the model's plain-text reply:

    <tool_call>
    {"name": "read_file", "arguments": {"path": "a.txt"}}
    </tool_call>

Results go back as a user message with <tool_result> blocks. The agent loop
does not know the difference - the provider turns text into ToolCalls and
ToolCalls back into text. A malformed block becomes a ToolCall with a
parse_error, so the model gets the error and can fix its format.
"""

from __future__ import annotations

import json
import re
import secrets
from typing import Any

from harness.tools.base import Tool
from harness.transcript import ToolCall

_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def tool_prompt(tools: list[Tool]) -> str:
    specs = []
    for t in sorted(tools, key=lambda t: t.name):
        d = t.definition()
        specs.append(json.dumps({"name": d["name"], "description": d["description"],
                                 "parameters": d["input_schema"]}, ensure_ascii=False))
    return (
        "\n\n# Tools\n"
        "You can call tools. To call one, write a block exactly like this, with a single JSON object "
        "inside:\n"
        "<tool_call>\n"
        '{"name": "<tool name>", "arguments": {<arguments matching the parameters>}}\n'
        "</tool_call>\n"
        "You may write several blocks in one reply. After your reply, the results come back in "
        "<tool_result> blocks, in the same order. Do not invent results: stop after your tool calls "
        "and wait. When the task is done, reply without any <tool_call> block.\n\n"
        "Available tools (JSON Schema parameters):\n" + "\n".join(specs)
    )


def parse_tool_calls(text: str) -> tuple[str, list[ToolCall]]:
    """Split a reply into visible text and tool calls."""
    calls = []
    for m in _BLOCK.finditer(text):
        raw = _FENCE.sub("", m.group(1).strip())
        call_id = "call_" + secrets.token_hex(4)
        try:
            obj = json.loads(raw)
            name = obj.get("name") if isinstance(obj, dict) else None
            args = obj.get("arguments", obj.get("parameters", {})) if isinstance(obj, dict) else None
            if isinstance(args, str):  # some models double-encode arguments
                args = json.loads(args)
            if not isinstance(name, str) or not isinstance(args, dict):
                raise ValueError('expected {"name": "...", "arguments": {...}}')
            calls.append(ToolCall(call_id, name, args))
        except ValueError as exc:
            calls.append(ToolCall(call_id, "invalid_tool_call", {}, parse_error=f"{exc}: {raw[:300]}"))
    # Anything after the last call is not trustworthy (often a hallucinated result).
    visible = text[: text.find("<tool_call>")] if calls else text
    return visible.strip(), calls


def render_calls(text: str, calls: list[ToolCall]) -> str:
    blocks = [f'<tool_call>\n{json.dumps({"name": c.name, "arguments": c.input}, ensure_ascii=False)}\n</tool_call>'
              for c in calls]
    return "\n".join(x for x in [text, *blocks] if x)


def render_results(results: list[Any]) -> str:
    out = []
    for r in results:
        status = ' status="error"' if r.is_error else ""
        out.append(f"<tool_result{status}>\n{r.content}\n</tool_result>")
    return "\n".join(out)
