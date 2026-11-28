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


# -- constrained JSON mode ---------------------------------------------------
# tool_calling = "json": every reply must be one JSON object that matches a
# schema built from the tools, and the server enforces it with a grammar
# (Ollama, llama.cpp, vLLM: `response_format: json_schema`). The model cannot
# produce a malformed call - only a wrong one. One action per turn.

def _hoist_defs(schema: dict[str, Any], prefix: str, defs: dict[str, Any]) -> dict[str, Any]:
    """Move a tool schema's local $defs to the root (refs resolve against the
    root of the combined schema), renaming them so tools cannot collide."""
    schema = json.loads(json.dumps(schema))
    local = schema.pop("$defs", None) or schema.pop("definitions", None) or {}
    for name, d in local.items():
        defs[f"{prefix}__{name}"] = d

    def fix(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                for root in ("#/$defs/", "#/definitions/"):
                    if ref.startswith(root):
                        node["$ref"] = f"#/$defs/{prefix}__{ref[len(root):]}"
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
        return node

    for name in list(defs):
        if name.startswith(prefix + "__"):
            fix(defs[name])
    return fix(schema)


def action_schema(tools: list[Tool]) -> dict[str, Any]:
    defs: dict[str, Any] = {}
    options = []
    for t in sorted(tools, key=lambda t: t.name):
        d = t.definition()
        options.append({"type": "object", "properties": {
            "tool": {"type": "string", "enum": [d["name"]]},
            "input": _hoist_defs(d["input_schema"], re.sub(r"\W", "_", d["name"]), defs),
        }, "required": ["tool", "input"]})
    options.append({"type": "object", "properties": {"final": {"type": "string"}}, "required": ["final"]})
    schema: dict[str, Any] = {"anyOf": options}
    if defs:
        schema["$defs"] = defs
    return schema


def json_prompt(tools: list[Tool]) -> str:
    specs = []
    for t in sorted(tools, key=lambda t: t.name):
        d = t.definition()
        specs.append(json.dumps({"tool": d["name"], "description": d["description"],
                                 "input": d["input_schema"]}, ensure_ascii=False))
    return (
        "\n\n# How to reply\n"
        "Every reply is exactly one JSON object, nothing else. Either call one tool:\n"
        '{"tool": "<tool name>", "input": {<arguments>}}\n'
        "and the result comes back in the next message; or, when the task is done:\n"
        '{"final": "<your answer or summary for the user>"}\n\n'
        "Tools:\n" + "\n".join(specs)
    )


def parse_json_action(text: str) -> tuple[str, list[ToolCall]]:
    raw = _FENCE.sub("", text.strip())
    call_id = "call_" + secrets.token_hex(4)
    try:
        obj = json.loads(raw)
    except ValueError as exc:
        return "", [ToolCall(call_id, "invalid_tool_call", {}, parse_error=f"{exc}: {raw[:300]}")]
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
        args = obj.get("input", {})
        if isinstance(args, dict):
            return "", [ToolCall(call_id, obj["tool"], args)]
    if isinstance(obj, dict) and isinstance(obj.get("final"), str):
        return obj["final"], []
    return "", [ToolCall(call_id, "invalid_tool_call", {},
                         parse_error=f'expected {{"tool": ..., "input": {{...}}}} or {{"final": ...}}: {raw[:300]}')]


def render_json_action(text: str, calls: list[ToolCall]) -> str:
    if calls:
        c = calls[0]
        return json.dumps({"tool": c.name, "input": c.input}, ensure_ascii=False)
    return json.dumps({"final": text}, ensure_ascii=False)


def render_json_results(results: list[Any]) -> str:
    return "\n\n".join(("Tool error:\n" if r.is_error else "Tool result:\n") + r.content for r in results)
