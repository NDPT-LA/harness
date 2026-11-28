"""Tool abstraction.

A tool = a name, a description the model reads, a pydantic model for the input
schema, and a function that runs it. The registry turns tools into API tool
definitions and dispatches tool_use blocks back to the right function.

Why pydantic: the model's JSON input is untrusted. We validate it before running
anything, and a validation failure goes back to the model as an error result so
it can correct itself - instead of crashing the loop.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolError(Exception):
    """Raise inside a tool to send a clean error message back to the model."""


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    # Sensitivity the tool itself declares for this result (int value of
    # harness.sensitivity.Level). The agent also scans content and paths.
    level: int = 0


@dataclass
class ToolContext:
    """Per-call information a tool may ask for (`wants_context=True`)."""

    level: int = 0  # current conversation sensitivity
    # Sensitivity of a workspace-relative path under the agent's path rules.
    # Tools that return content from many files (grep) use it to declare the
    # level of what they return.
    path_level: Callable[[str], int] | None = None


@dataclass
class Tool:
    name: str
    description: str
    input_model: type[BaseModel] | None
    fn: Callable[..., Any]  # (args) or (args, ctx) -> str | ToolOutcome
    # Tools that change the world (write files, run commands) need approval.
    requires_approval: bool = False
    # Anthropic-defined tools (e.g. memory) send a fixed type instead of a
    # schema; the model already knows their input shape.
    native_definition: dict[str, Any] | None = None
    # Safe to run concurrently with other calls in the same turn.
    parallel_safe: bool = False
    # If True, fn is called as fn(args, ctx: ToolContext).
    wants_context: bool = False
    # For tools defined by a raw JSON Schema (e.g. from MCP servers) instead
    # of a pydantic model: input is validated against it and passed as a dict.
    json_schema: dict[str, Any] | None = None
    # Taint tracking: True if the result is the harness's own text (e.g.
    # "Edited a.py"), not content from files, commands or servers. Untrusted
    # results taint the conversation (harness.permissions, tainted rules).
    trusted_output: bool = False

    def definition(self) -> dict[str, Any]:
        """Generic JSON-Schema definition (works with every provider).

        Providers that know an Anthropic-defined tool use `native_definition`
        instead; this method never returns it.
        """
        if self.json_schema is not None:
            return {"name": self.name, "description": self.description, "input_schema": self.json_schema}
        assert self.input_model is not None, f"tool {self.name} has neither input_model nor json_schema"
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": schema,
        }


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self.tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        # Sorted for a deterministic order: keeps the prompt-cache prefix stable.
        return [self.tools[name].native_definition or self.tools[name].definition()
                for name in sorted(self.tools)]

    def get(self, name: str) -> Tool | None:
        return self.tools.get(name)

    def run(self, name: str, raw_input: Any, ctx: ToolContext | None = None) -> ToolOutcome:
        tool = self.tools.get(name)
        if tool is None:
            return ToolOutcome(f"Unknown tool: {name}", is_error=True)
        if tool.json_schema is not None:
            import jsonschema

            try:
                jsonschema.validate(raw_input, tool.json_schema)
            except jsonschema.ValidationError as exc:
                return ToolOutcome(f"Invalid input for {name}: {exc.message}", is_error=True)
            except jsonschema.SchemaError:
                pass  # a server's broken schema: let the server judge the input
            args = raw_input
        else:
            try:
                assert tool.input_model is not None
                args = tool.input_model.model_validate(raw_input)
            except ValidationError as exc:
                return ToolOutcome(f"Invalid input for {name}: {exc}", is_error=True)
        try:
            out = tool.fn(args, ctx or ToolContext()) if tool.wants_context else tool.fn(args)
            return out if isinstance(out, ToolOutcome) else ToolOutcome(str(out))
        except ToolError as exc:
            return ToolOutcome(str(exc), is_error=True)
        except Exception as exc:  # a tool bug must not kill the agent loop
            return ToolOutcome(f"{type(exc).__name__}: {exc}", is_error=True)
