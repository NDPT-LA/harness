"""Client-side backend for Anthropic's memory tool (`memory_20250818`).

The model already knows this tool's schema - we only declare
`{"type": "memory_20250818", "name": "memory"}` and execute its commands.
Files live under one directory on disk and survive across sessions; the model
addresses them as `/memories/...`.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, RootModel

from harness.tools.base import Tool, ToolContext, ToolError, ToolOutcome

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


LEVELS_FILE = ".levels.json"


class MemoryStore:
    """Files under one directory, plus a sidecar recording each file's
    sensitivity: the conversation level at the time it was last written.
    Reading a file returns that level, so a secret saved during a restricted
    (local-only) session cannot leak into a later cloud session."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # -- sensitivity sidecar --------------------------------------------
    def _levels(self) -> dict[str, int]:
        f = self.dir / LEVELS_FILE
        return json.loads(f.read_text()) if f.exists() else {}

    def _save_levels(self, levels: dict[str, int]) -> None:
        (self.dir / LEVELS_FILE).write_text(json.dumps(levels, indent=1, sort_keys=True))

    def _key(self, real: Path) -> str:
        return str(real.relative_to(self.dir))

    def level_of(self, real: Path) -> int:
        levels = self._levels()
        if real.is_dir():
            prefix = "" if real == self.dir else self._key(real) + "/"
            return max((v for k, v in levels.items() if k.startswith(prefix)), default=0)
        return levels.get(self._key(real), 0)

    def _mark(self, real: Path, level: int, keep_max: bool) -> None:
        levels = self._levels()
        key = self._key(real)
        levels[key] = max(level, levels.get(key, 0)) if keep_max else level
        self._save_levels(levels)

    def _forget(self, real: Path, rename_to: Path | None = None) -> None:
        levels, prefix = self._levels(), self._key(real)
        for k in [k for k in levels if k == prefix or k.startswith(prefix + "/")]:
            v = levels.pop(k)
            if rename_to is not None:
                levels[self._key(rename_to) + k[len(prefix):]] = v
        self._save_levels(levels)

    def run(self, cmd: "MemoryCommand", level: int = 0) -> ToolOutcome:
        with self._lock:
            c = cmd.root
            text = self.execute(cmd)
            if isinstance(c, View):
                return ToolOutcome(text, level=self.level_of(self._real(c.path)))
            if isinstance(c, Create):
                self._mark(self._real(c.path), level, keep_max=False)
            elif isinstance(c, (StrReplace, Insert)):
                # Editing keeps whatever was already in the file.
                self._mark(self._real(c.path), level, keep_max=True)
            elif isinstance(c, Delete):
                self._forget(self._real(c.path))
            elif isinstance(c, Rename):
                self._forget(self._real(c.old_path), rename_to=self._real(c.new_path))
            return ToolOutcome(text)

    def _real(self, virtual: str) -> Path:
        if not (virtual == VIRTUAL_ROOT or virtual.startswith(VIRTUAL_ROOT + "/")):
            raise ToolError(f"Memory paths must start with {VIRTUAL_ROOT}: {virtual}")
        real = (self.dir / virtual[len(VIRTUAL_ROOT):].lstrip("/")).resolve()
        if real != self.dir and self.dir not in real.parents:
            raise ToolError(f"Path escapes the memory directory: {virtual}")
        if real.name == LEVELS_FILE:
            raise ToolError("That file is reserved")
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
                items = sorted(p.relative_to(self.dir) for p in real.rglob("*")
                               if p.is_file() and p.name != LEVELS_FILE)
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


class MemoryInput(BaseModel):
    """Flat schema for providers without the native memory tool."""

    command: Literal["view", "create", "str_replace", "insert", "delete", "rename"]
    path: str | None = Field(None, description="Path under /memories (all commands except rename).")
    file_text: str | None = Field(None, description="create: full file contents.")
    old_str: str | None = Field(None, description="str_replace: exact text to replace (must be unique).")
    new_str: str | None = Field(None, description="str_replace: replacement text.")
    insert_line: int | None = Field(None, description="insert: line number to insert after (0 = top).")
    insert_text: str | None = Field(None, description="insert: text to insert.")
    view_range: list[int] | None = Field(None, description="view: [start, end] line range.")
    old_path: str | None = Field(None, description="rename: current path.")
    new_path: str | None = Field(None, description="rename: new path.")


MEMORY_DESCRIPTION = (
    "Persistent memory that survives across sessions, stored as files under /memories. "
    "View /memories at the start of a task. Save durable facts (user preferences, project "
    "conventions, lessons learned), not transient task details."
)


def memory_tool(store: MemoryStore) -> Tool:
    def run(args: MemoryInput, ctx: ToolContext) -> ToolOutcome:
        data = {k: v for k, v in args.model_dump().items() if v is not None}
        if data["command"] == "view" and not data.get("path"):
            data["path"] = VIRTUAL_ROOT  # smaller models often omit it
        return store.run(MemoryCommand.model_validate(data), level=ctx.level)

    return Tool(
        name="memory",
        description=MEMORY_DESCRIPTION,
        input_model=MemoryInput,
        fn=run,
        wants_context=True,
        # Claude has this tool built in; other providers get the flat schema.
        native_definition={"type": "memory_20250818", "name": "memory"},
    )
