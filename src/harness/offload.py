"""Offload large tool results: keep the head and the tail in the context,
store the whole output, and let the model page or search it on demand.

    exit_code=1 ... (head) ...
    ...[48,213 chars omitted; full output stored as out_3: read_output(id="out_3", offset=, limit=) or
       read_output(id="out_3", grep="FAILED")]
    ... (tail: the pytest summary) ...

Plain truncation keeps the head and drops the end - exactly where a test
run's summary and a stack trace's cause are. Head + tail + a handle keeps
the context small without losing anything. Each stored output remembers
the sensitivity level it was classified at, and read_output declares that
level again, so paging through a secret file's output cannot launder it.
Outputs live in memory for the session only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from harness.sensitivity import Level
from harness.tools.base import Tool, ToolError, ToolOutcome


@dataclass
class OutputStore:
    limit: int = 8000  # results longer than this are offloaded
    outputs: dict[str, tuple[str, Level]] = field(default_factory=dict)

    def offload(self, text: str, level: Level) -> str:
        if len(text) <= self.limit:
            return text
        oid = f"out_{len(self.outputs) + 1}"
        self.outputs[oid] = (text, level)
        head, tail = text[: self.limit * 2 // 3], text[-(self.limit // 3):]
        omitted = len(text) - len(head) - len(tail)
        return (f"{head}\n\n...[{omitted:,} chars omitted ({text.count(chr(10)) + 1} lines in all); full output "
                f'stored as {oid}: read_output(id="{oid}", offset=<line>, limit=<lines>) or '
                f'read_output(id="{oid}", grep="<regex>")]\n\n{tail}')


class ReadOutputInput(BaseModel):
    id: str = Field(description="The id from an '[... stored as out_N ...]' notice.")
    offset: int = Field(0, ge=0, description="First line (0-based).")
    limit: int = Field(200, ge=1, le=2000, description="Number of lines.")
    grep: str | None = Field(None, description="Instead of a range: lines matching this regex, with numbers.")


def read_output_tool(store: OutputStore) -> Tool:
    def run(args: ReadOutputInput) -> ToolOutcome:
        if args.id not in store.outputs:
            raise ToolError(f"Unknown output id {args.id!r} (outputs are kept for this session only).")
        text, level = store.outputs[args.id]
        lines = text.splitlines()
        if args.grep:
            try:
                rx = re.compile(args.grep)
            except re.error as exc:
                raise ToolError(f"Bad regex: {exc}")
            hits = [f"{i}: {ln}" for i, ln in enumerate(lines) if rx.search(ln)][:500]
            body = "\n".join(hits) or "(no matching lines)"
        else:
            chunk = lines[args.offset: args.offset + args.limit]
            body = "\n".join(chunk) + (f"\n...[{len(lines) - args.offset - len(chunk)} more lines]"
                                       if args.offset + len(chunk) < len(lines) else "")
        # Paging must not exceed the store's own limit, or it would refill the context.
        if len(body) > store.limit:
            body = body[: store.limit] + "\n...[cut: ask for fewer lines]"
        return ToolOutcome(body, level=int(level))

    return Tool("read_output", "Read part of a long tool output that was stored instead of shown in full.",
                ReadOutputInput, run, parallel_safe=True)
