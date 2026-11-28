"""Skills: packaged instructions (and optional scripts) loaded on demand.

A skill is a folder with a SKILL.md (same layout as Claude Code / Agent Skills):

    my-skill/
      SKILL.md          ---
                        name: my-skill
                        description: When to use it, in one or two sentences.
                        ---
                        Full instructions...
      scripts/run.py    optional files the instructions refer to

Searched in ~/.harness/skills, <workspace>/.harness/skills and
<workspace>/.claude/skills. Progressive disclosure keeps context small: only
each skill's name and description go into the system prompt; the model calls
the `skill` tool to load the full instructions (or one of its files) when a
task matches. This is the cheap alternative to MCP that Pi's author argues for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from harness.instructions import InstructionFile
from harness.tools.base import Tool, ToolError

MAX_FILE_CHARS = 40_000


@dataclass
class Skill:
    name: str
    description: str
    dir: Path
    body: str


def parse_skill(path: Path) -> Skill:
    text = path.read_text(errors="replace")
    meta: dict[str, str] = {}
    body = text
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end == -1:
            raise ValueError(f"{path}: unterminated frontmatter")
        for line in text[3:end].strip().splitlines():
            if ":" in line and not line.startswith((" ", "\t", "#")):
                key, _, value = line.partition(":")
                meta[key.strip()] = value.strip().strip("\"'")
        body = text[end + 4:].lstrip("\n")
    name = meta.get("name") or path.parent.name
    description = meta.get("description", "")
    if not description:
        raise ValueError(f"{path}: frontmatter needs a description")
    return Skill(name, description, path.parent.resolve(), body)


def discover_skills(workspace: str | Path, extra_dirs: list[str | Path] | None = None,
                    on_error=None) -> dict[str, Skill]:
    roots = [Path("~/.harness/skills").expanduser(),
             Path(workspace) / ".harness" / "skills",
             Path(workspace) / ".claude" / "skills",
             *[Path(d).expanduser() for d in extra_dirs or []]]
    skills: dict[str, Skill] = {}
    for root in roots:
        for skill_md in sorted(root.glob("*/SKILL.md")) if root.is_dir() else []:
            try:
                s = parse_skill(skill_md)
            except (ValueError, OSError) as exc:
                if on_error:
                    on_error(str(exc))
                continue
            skills[s.name] = s  # later roots (project) override earlier ones (personal)
    return skills


def skills_index(skills: dict[str, Skill]) -> InstructionFile | None:
    """The system-prompt part: names and descriptions only."""
    if not skills:
        return None
    lines = [f"- {s.name}: {s.description}" for s in sorted(skills.values(), key=lambda s: s.name)]
    text = ("Skills are packaged instructions for specific tasks. When a task matches a skill's "
            "description, call the `skill` tool with its name before starting, and follow what it "
            "says.\n\nAvailable skills:\n" + "\n".join(lines))
    return InstructionFile(Path("skills"), text)


class SkillInput(BaseModel):
    name: str = Field(description="Skill name from the list in the system prompt.")
    file: str | None = Field(None, description="Optional: a file inside the skill folder to read "
                                               "(e.g. 'reference.md'), as listed when the skill loads.")


def skill_tool(skills: dict[str, Skill]) -> Tool:
    def run(args: SkillInput) -> str:
        s = skills.get(args.name)
        if s is None:
            raise ToolError(f"Unknown skill {args.name!r}. Available: {', '.join(sorted(skills)) or 'none'}")
        if args.file:
            target = (s.dir / args.file).resolve()
            if s.dir not in target.parents or not target.is_file():
                raise ToolError(f"No file {args.file!r} in skill {s.name}")
            return target.read_text(errors="replace")[:MAX_FILE_CHARS]
        files = sorted(str(p.relative_to(s.dir)) for p in s.dir.rglob("*")
                       if p.is_file() and p.name != "SKILL.md")
        listing = ("\n\nFiles in this skill (read with file=..., run scripts by absolute path):\n"
                   + "\n".join(f"- {f}" for f in files)) if files else ""
        return f"# Skill: {s.name}\nFolder: {s.dir}\n\n{s.body[:MAX_FILE_CHARS]}{listing}"

    return Tool("skill", "Load a skill's full instructions (or one of its files) by name.", SkillInput, run)
