"""Built-in tools: a minimal coding-agent toolset confined to one workspace."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from harness.tools.base import Tool, ToolError, ToolRegistry

MAX_OUTPUT_CHARS = 20_000


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n...[truncated {len(text) - MAX_OUTPUT_CHARS} chars]"


class Workspace:
    """Every file path the model gives is resolved inside this root."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def resolve(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise ToolError(f"Path escapes the workspace: {rel}")
        return path


class ShellRunner(Protocol):
    def argv(self, command: str, root: Path) -> list[str]: ...


class LocalShell:
    """Runs on your machine. Only as safe as the permission policy."""

    def argv(self, command: str, root: Path) -> list[str]:
        return ["/bin/sh", "-c", command]


class DockerShell:
    """Runs each command in a throwaway container.

    - only the workspace is mounted (at /workspace), nothing else of the host
    - no network by default, so a malicious command cannot exfiltrate data
    - memory / CPU / process limits; container removed after each command
    """

    def __init__(self, image: str = "python:3.11-slim", network: bool = False):
        self.image = image
        self.network = network

    def argv(self, command: str, root: Path) -> list[str]:
        return [
            "docker", "run", "--rm", "-i",
            "--network", "bridge" if self.network else "none",
            "--memory", "1g", "--cpus", "1", "--pids-limit", "256",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-v", f"{root}:/workspace", "-w", "/workspace",
            self.image, "sh", "-c", command,
        ]


class ListDirInput(BaseModel):
    path: str = Field(".", description="Directory relative to the workspace root.")


class ReadFileInput(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")


class WriteFileInput(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")
    content: str = Field(description="Full new contents of the file.")


class RunShellInput(BaseModel):
    command: str = Field(description="Shell command, run with the workspace root as cwd.")
    timeout_s: int = Field(60, ge=1, le=600)


def default_registry(workspace: Workspace, shell: ShellRunner | None = None) -> ToolRegistry:
    shell = shell or LocalShell()

    def list_dir(args: ListDirInput) -> str:
        path = workspace.resolve(args.path)
        if not path.is_dir():
            raise ToolError(f"Not a directory: {args.path}")
        entries = sorted(path.iterdir())
        lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries]
        return "\n".join(lines) or "(empty)"

    def read_file(args: ReadFileInput) -> str:
        path = workspace.resolve(args.path)
        if not path.is_file():
            raise ToolError(f"File not found: {args.path}")
        return _truncate(path.read_text(errors="replace"))

    def write_file(args: WriteFileInput) -> str:
        path = workspace.resolve(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content)
        return f"Wrote {len(args.content)} chars to {args.path}"

    def run_shell(args: RunShellInput) -> str:
        try:
            proc = subprocess.run(
                shell.argv(args.command, workspace.root),
                cwd=workspace.root,
                capture_output=True,
                text=True,
                timeout=args.timeout_s,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"Command timed out after {args.timeout_s}s")
        out = f"exit_code={proc.returncode}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        return _truncate(out)

    registry = ToolRegistry()
    registry.register(Tool("list_dir", "List entries of a directory in the workspace.", ListDirInput, list_dir))
    registry.register(Tool("read_file", "Read a UTF-8 text file from the workspace.", ReadFileInput, read_file))
    registry.register(
        Tool("write_file", "Create or overwrite a text file in the workspace.", WriteFileInput, write_file,
             requires_approval=True)
    )
    registry.register(
        Tool("run_shell", "Run a shell command in the workspace and return exit code, stdout and stderr.",
             RunShellInput, run_shell, requires_approval=True)
    )
    return registry
