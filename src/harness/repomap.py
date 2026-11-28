"""Repo map: a compact outline of the codebase (files, classes, functions with
their signatures), ranked by how much the rest of the code refers to them.

    shop/users.py  (refs 7)
      def get_user(user_id)
      class UserStore:
        def add(self, name: str) -> int

Without it, a model starts every task blind and spends turns on list_dir /
grep / read_file just to find where things are; small models often give up
or guess (the rename eval trusted one empty grep). Aider popularised the
idea; this version needs nothing beyond the standard library:
- Python: `ast` (exact signatures, nested methods);
- other languages: a few regexes for the common definition forms;
- ranking: for every defined name, count the files *other than its own*
  that mention it; files whose symbols are used most come first. The map is
  cut to a character budget.

It goes into the system prompt once at session start (like the root
AGENTS.md, so the prompt cache stays stable); `repo_map(path)` returns a
fuller map of a sub-directory on demand. Files that the sensitivity rules
classify above public by *path* are left out of the startup map, so a
private directory does not raise the level of every conversation.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from harness.tools.base import Tool, ToolContext, ToolError, ToolOutcome
from harness.tools.builtin import Workspace

MAX_FILE_BYTES = 200_000
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_REGEX_DEFS = {
    (".js", ".jsx", ".ts", ".tsx", ".mjs"): [
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)\s*\([^)]*\)",
        r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+(\w+)",
        r"^\s*(?:export\s+)?(?:const|let)\s+(\w+)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>",
        r"^\s*(?:export\s+)?(?:interface|type)\s+(\w+)",
    ],
    (".go",): [r"^func\s+(?:\([^)]*\)\s*)?(\w+)\s*\([^)]*\)", r"^type\s+(\w+)\s+(?:struct|interface)"],
    (".rs",): [r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+(\w+)",
               r"^\s*(?:pub\s+)?(?:struct|enum|trait)\s+(\w+)"],
    (".java", ".kt", ".cs"): [r"^\s*(?:public|private|protected|internal)?\s*(?:static\s+)?(?:final\s+)?"
                               r"(?:class|interface|enum|record)\s+(\w+)"],
    (".rb",): [r"^\s*def\s+(?:self\.)?(\w+[?!]?)", r"^\s*(?:class|module)\s+(\w+)"],
    (".php",): [r"^\s*(?:public|private|protected)?\s*(?:static\s+)?function\s+(\w+)", r"^\s*class\s+(\w+)"],
}


@dataclass
class FileOutline:
    path: str
    lines: list[str] = field(default_factory=list)  # rendered definitions, indented
    names: list[str] = field(default_factory=list)  # defined names, for ranking
    score: int = 0


def _signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"{prefix} {fn.name}({ast.unparse(fn.args)}){ret}"


def outline_python(source: str) -> tuple[list[str], list[str]]:
    tree = ast.parse(source)
    lines, names = [], []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name.startswith("_"):
            continue  # private helpers: noise in an outline
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines.append(_signature(node))
            names.append(node.name)
        elif isinstance(node, ast.ClassDef):
            bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
            lines.append(f"class {node.name}{bases}:")
            names.append(node.name)
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and \
                        (not sub.name.startswith("_") or sub.name == "__init__"):
                    lines.append("  " + _signature(sub))  # methods: shown, not ranked
                    # (common method names like run/get would swamp the ranking)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    lines.append(f"{t.id} = ...")
                    names.append(t.id)
    return lines, names


def outline_regex(source: str, suffix: str) -> tuple[list[str], list[str]]:
    patterns = next((p for exts, p in _REGEX_DEFS.items() if suffix in exts), None)
    if not patterns:
        return [], []
    lines, names = [], []
    for raw in source.splitlines():
        for pat in patterns:
            m = re.match(pat, raw)
            if m:
                lines.append(raw.strip().rstrip("{").strip()[:160])
                names.append(m.group(1))
                break
    return lines, names


def outline_file(path: Path, rel: str) -> FileOutline | None:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        source = path.read_text()
    except (OSError, UnicodeDecodeError):
        return None
    try:
        lines, names = outline_python(source) if path.suffix == ".py" else outline_regex(source, path.suffix)
    except SyntaxError:
        lines, names = ["(does not parse)"], []
    return FileOutline(rel, lines, names) if lines else None


def build(workspace: Workspace, base: str = ".", budget: int = 6000,
          include: Callable[[str], bool] | None = None) -> str:
    root = workspace.resolve(base)
    outlines: list[FileOutline] = []
    texts: dict[str, str] = {}
    for p in workspace.iter_files(root):
        rel = workspace.rel(p)
        if include and not include(rel):
            continue
        o = outline_file(p, rel)
        if o:
            outlines.append(o)
        if p.suffix and p.stat().st_size <= MAX_FILE_BYTES:
            try:
                texts[rel] = p.read_text()
            except (OSError, UnicodeDecodeError):
                pass
    if not outlines:
        return ""
    # Which files mention each word (once per file).
    mentions: Counter[str] = Counter()
    for text in texts.values():
        mentions.update(set(_WORD.findall(text)))
    for o in outlines:
        own = set(_WORD.findall(texts.get(o.path, "")))
        o.score = sum(mentions[n] - (1 if n in own else 0) for n in set(o.names))
    outlines.sort(key=lambda o: (-o.score, o.path))
    out, used, left_out = [], 0, 0
    for o in outlines:
        block = f"{o.path}" + (f"  (refs {o.score})" if o.score else "") + "\n" + \
                "\n".join("  " + ln for ln in o.lines)
        if used + len(block) > budget:
            left_out += 1
            continue
        out.append(block)
        used += len(block) + 1
    if left_out:
        out.append(f"... {left_out} more file(s); call repo_map(path) for a directory")
    return "\n".join(out)


def startup_map(workspace: Workspace, path_level: Callable[[str], int] | None = None, budget: int = 6000) -> str:
    """The map for the system prompt: files with a path-based sensitivity
    above public are left out."""
    include = (lambda rel: path_level(rel) == 0) if path_level else None
    body = build(workspace, ".", budget, include)
    if not body:
        return ""
    return ("Outline of the codebase (definitions, most-referenced files first). Use it to go straight "
            "to the right file; read files before editing them.\n" + body)


def as_instruction(workspace: Workspace, path_level: Callable[[str], int] | None = None, budget: int = 6000):
    """The startup map as an instruction block for Agent(instructions=...)."""
    from harness.instructions import InstructionFile

    text = startup_map(workspace, path_level, budget)
    return [InstructionFile(workspace.root / "(repo map)", text)] if text else []


class RepoMapInput(BaseModel):
    path: str = Field(".", description="Directory to outline, relative to the workspace.")


def repo_map_tool(workspace: Workspace) -> Tool:
    def run(args: RepoMapInput, ctx: ToolContext) -> ToolOutcome:
        base = workspace.resolve(args.path)
        if not base.is_dir():
            raise ToolError(f"Not a directory: {args.path}")
        text = build(workspace, args.path, budget=20_000) or "(no definitions found)"
        level = 0
        if ctx.path_level:
            for p in workspace.iter_files(base):
                level = max(level, ctx.path_level(workspace.rel(p)))
        return ToolOutcome(text, level=level)

    return Tool("repo_map", "Outline of the classes and functions (with signatures) under a directory, "
                "most-referenced files first. Cheaper than reading files to find where something is.",
                RepoMapInput, run, parallel_safe=True, wants_context=True)
