"""Client-side backend for Anthropic's memory tool (`memory_20250818`).

The model already knows this tool's schema - we only declare
`{"type": "memory_20250818", "name": "memory"}` and execute its commands.
Files live under one directory on disk and survive across sessions; the model
addresses them as `/memories/...`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, RootModel

from harness.tools.base import Tool, ToolError

VIRTUAL_ROOT = "/memories"


class View(BaseModel):
    command: Literal["view"]
    path: str
    view_range: list[int] | None = None


class Create(BaseModel):
    command: Literal["create"]
    path: str
    file_text: str


class StrReplace(BaseModel):
    command: Literal["str_replace"]
    path: str
    old_str: str
    new_str: str


class Insert(BaseModel):
    command: Literal["insert"]
    path: str
    insert_line: int
    insert_text: str


class Delete(BaseModel):
    command: Literal["delete"]
    path: str


class Rename(BaseModel):
    command: Literal["rename"]
    old_path: str
    new_path: str


class MemoryCommand(RootModel):
    root: Annotated[Union[View, Create, StrReplace, Insert, Delete, Rename], Field(discriminator="command")]


class MemoryStore:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)

    def _real(self, virtual: str) -> Path:
        if not (virtual == VIRTUAL_ROOT or virtual.startswith(VIRTUAL_ROOT + "/")):
            raise ToolError(f"Memory paths must start with {VIRTUAL_ROOT}: {virtual}")
        real = (self.dir / virtual[len(VIRTUAL_ROOT):].lstrip("/")).resolve()
        if real != self.dir and self.dir not in real.parents:
            raise ToolError(f"Path escapes the memory directory: {virtual}")
        return real

    def _file(self, virtual: str) -> Path:
        real = self._real(virtual)
        if not real.is_file():
            raise ToolError(f"No such memory file: {virtual}")
        return real

    def execute(self, cmd: MemoryCommand) -> str:
        c = cmd.root
        if isinstance(c, View):
            real = self._real(c.path)
            if real.is_dir():
                items = sorted(p.relative_to(self.dir) for p in real.rglob("*") if p.is_file())
                listing = "\n".join(f"{VIRTUAL_ROOT}/{p}" for p in items)
                return f"Directory {c.path}:\n{listing or '(empty)'}"
            lines = self._file(c.path).read_text().splitlines()
            start, end = 1, len(lines)
            if c.view_range:
                start = max(1, c.view_range[0])
                end = len(lines) if len(c.view_range) < 2 or c.view_range[1] == -1 else c.view_range[1]
            return "\n".join(f"{i:6}\t{lines[i - 1]}" for i in range(start, min(end, len(lines)) + 1))
        if isinstance(c, Create):
            real = self._real(c.path)
            real.parent.mkdir(parents=True, exist_ok=True)
            real.write_text(c.file_text)
            return f"Created {c.path}"
        if isinstance(c, StrReplace):
            real = self._file(c.path)
            text = real.read_text()
            count = text.count(c.old_str)
            if count != 1:
                raise ToolError(f"old_str must appear exactly once in {c.path}, found {count}")
            real.write_text(text.replace(c.old_str, c.new_str, 1))
            return f"Edited {c.path}"
        if isinstance(c, Insert):
            real = self._file(c.path)
            lines = real.read_text().splitlines()
            if not 0 <= c.insert_line <= len(lines):
                raise ToolError(f"insert_line out of range 0..{len(lines)}")
            lines[c.insert_line:c.insert_line] = c.insert_text.rstrip("\n").splitlines()
            real.write_text("\n".join(lines) + "\n")
            return f"Inserted into {c.path}"
        if isinstance(c, Delete):
            real = self._real(c.path)
            if real == self.dir:
                raise ToolError("Refusing to delete the memory root")
            if real.is_dir():
                shutil.rmtree(real)
            elif real.is_file():
                real.unlink()
            else:
                raise ToolError(f"No such memory path: {c.path}")
            return f"Deleted {c.path}"
        if isinstance(c, Rename):
            src, dst = self._real(c.old_path), self._real(c.new_path)
            if not src.exists():
                raise ToolError(f"No such memory path: {c.old_path}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            return f"Renamed {c.old_path} -> {c.new_path}"
        raise ToolError("Unknown memory command")


def memory_tool(store: MemoryStore) -> Tool:
    return Tool(
        name="memory",
        description="",
        input_model=MemoryCommand,
        fn=store.execute,
        native_definition={"type": "memory_20250818", "name": "memory"},
    )
