"""Project instructions (AGENTS.md), the convention Codex, Pi, Gemini CLI and
others share for telling an agent how a repository works.

Loaded once at session start into the system prompt, outermost first:
    ~/.harness/AGENTS.md       personal, all projects
    <workspace>/AGENTS.md      this project
Nested AGENTS.md files below the workspace root are delivered just in time
by the file tools (Workspace.jit_instructions), so the system prompt - and
with it the prompt cache - never changes mid-session.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 32_000


@dataclass
class InstructionFile:
    path: Path
    text: str


def load_instructions(workspace_root: str | Path, names: tuple[str, ...] = ("AGENTS.md",),
                      global_dir: str | Path | None = "~/.harness") -> list[InstructionFile]:
    candidates: list[Path] = []
    if global_dir:
        candidates += [Path(global_dir).expanduser() / n for n in names]
    candidates += [Path(workspace_root).resolve() / n for n in names]
    files, budget = [], MAX_CHARS
    for path in candidates:
        if not path.is_file() or budget <= 0:
            continue
        text = path.read_text(errors="replace")
        if len(text) > budget:
            text = text[:budget] + "\n...[truncated]"
        budget -= len(text)
        files.append(InstructionFile(path, text))
    return files


def render_instructions(files: list[InstructionFile]) -> str:
    if not files:
        return ""
    blocks = "\n\n".join(f'<instructions path="{f.path}">\n{f.text}\n</instructions>' for f in files)
    return ("\n\n# Project instructions\nThese come from AGENTS.md files. Follow them; more specific "
            "files (deeper in the tree) take precedence.\n\n" + blocks)
