"""apply_patch: several edits in several files in one call (Codex's format).

    *** Begin Patch
    *** Update File: shop/users.py
    @@ def get_usr(user_id):
    -def get_usr(user_id):
    +def get_user(user_id):
    *** Add File: shop/NOTES.md
    +renamed get_usr -> get_user
    *** Delete File: shop/old.py
    *** End Patch

Lines in a hunk start with " " (context), "-" (remove) or "+" (add); an
`@@` line may name a nearby line to anchor the search. A hunk is located
by its context and removed lines - exactly first, then ignoring
whitespace (harness.tools.fuzzy) - searching forward from the previous
hunk. The patch is atomic: every hunk must apply, or no file is touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from harness.tools.base import Tool, ToolError
from harness.tools.fuzzy import find, needs_reindent, reindent_lines


@dataclass
class Hunk:
    anchor: str = ""
    old: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)


@dataclass
class FileOp:
    kind: str  # update | add | delete
    path: str
    hunks: list[Hunk] = field(default_factory=list)
    content: list[str] = field(default_factory=list)  # for add
    move_to: str | None = None


def parse(patch: str) -> list[FileOp]:
    lines = patch.strip("\n").split("\n")
    if lines and lines[0].strip() == "*** Begin Patch":
        lines = lines[1:]
    if lines and lines[-1].strip() == "*** End Patch":
        lines = lines[:-1]
    ops: list[FileOp] = []
    cur: FileOp | None = None
    hunk: Hunk | None = None
    for ln in lines:
        ops_by_prefix = (("*** Update File: ", "update"), ("*** Add File: ", "add"), ("*** Delete File: ", "delete"))
        for prefix, kind in ops_by_prefix:
            if ln.startswith(prefix):
                cur, hunk = FileOp(kind, ln[len(prefix):].strip()), None
                ops.append(cur)
                break
        else:
            if cur is None:
                if ln.strip():
                    raise ToolError(f"patch: expected '*** Update/Add/Delete File: <path>', got {ln[:80]!r}")
                continue
            if ln.startswith("*** Move to: "):
                cur.move_to = ln[len("*** Move to: "):].strip()
            elif ln.startswith("*** End of File"):
                continue
            elif cur.kind == "add":
                if not ln.startswith("+") and ln:
                    raise ToolError(f"patch: lines of an added file start with '+' ({cur.path})")
                cur.content.append(ln[1:])
            elif cur.kind == "delete":
                if ln.strip():
                    raise ToolError(f"patch: a deleted file has no body ({cur.path})")
            elif ln.startswith("@@"):
                hunk = Hunk(anchor=ln[2:].strip())
                cur.hunks.append(hunk)
            else:
                if hunk is None:
                    hunk = Hunk()
                    cur.hunks.append(hunk)
                tag, body = (ln[:1], ln[1:]) if ln else (" ", "")
                if tag == " ":
                    hunk.old.append(body)
                    hunk.new.append(body)
                elif tag == "-":
                    hunk.old.append(body)
                elif tag == "+":
                    hunk.new.append(body)
                else:
                    raise ToolError(f"patch: hunk lines start with ' ', '-' or '+', got {ln[:80]!r} in {cur.path}")
    if not ops:
        raise ToolError("patch: no file operations found")
    return ops


def apply_hunks(text: str, hunks: list[Hunk], path: str) -> tuple[str, list[str]]:
    lines = text.split("\n")
    notes, pos = [], 0
    for n, h in enumerate(hunks, 1):
        if not h.old:  # pure insertion: after the anchor line, or at the end
            at = len(lines)
            if h.anchor:
                idx = [i for i in range(pos, len(lines)) if lines[i].strip() == h.anchor.strip()]
                if not idx:
                    raise ToolError(f"patch: {path} hunk {n}: anchor {h.anchor!r} not found")
                at = idx[0] + 1
            lines[at:at] = h.new
            pos = at + len(h.new)
            continue
        start = pos
        if h.anchor:
            idx = [i for i in range(pos, len(lines)) if h.anchor.strip() and h.anchor.strip() in lines[i]]
            if idx:
                start = idx[0]
        exact = [i for i in range(start, len(lines) - len(h.old) + 1) if lines[i:i + len(h.old)] == h.old]
        if exact:
            i, new = exact[0], h.new
        else:
            fuzzy = [m for m in find(lines, h.old) if m.start >= start]
            if not fuzzy:
                raise ToolError(f"patch: {path} hunk {n} does not match the file (context and '-' lines must "
                                f"be the current text). First line: {h.old[0][:80]!r}")
            m = fuzzy[0]
            i, new = m.start, h.new
            if needs_reindent(m):
                new = reindent_lines(new, m)
            notes.append(f"{path} hunk {n} matched ignoring {m.how.replace('-', ' ')}")
        lines[i:i + len(h.old)] = new
        pos = i + len(new)
    return "\n".join(lines), notes


class ApplyPatchInput(BaseModel):
    patch: str = Field(description="The patch, from '*** Begin Patch' to '*** End Patch'.")


DESCRIPTION = (
    "Change several files at once. Format:\n*** Begin Patch\n*** Update File: path\n@@ optional line near the change\n"
    " context line\n-removed line\n+added line\n*** Add File: path\n+content\n*** Delete File: path\n*** End Patch\n"
    "Context and '-' lines must match the current file. All hunks apply, or nothing does."
)


def apply_patch_tool(workspace) -> Tool:
    def run(args: ApplyPatchInput) -> str:
        ops = parse(args.patch)
        planned: dict[str, str | None] = {}  # resolved path -> new content (None: delete)
        notes, touched = [], []
        for op in ops:
            for rel in filter(None, (op.path, op.move_to)):
                if ".git" in rel.replace("\\", "/").split("/"):
                    raise ToolError("patch: files under .git cannot be changed")
            path = workspace.resolve(op.path)
            if op.kind == "add":
                if path.exists():
                    raise ToolError(f"patch: {op.path} already exists (use Update File)")
                planned[str(path)] = "\n".join(op.content) + ("\n" if op.content else "")
            elif op.kind == "delete":
                if not path.is_file():
                    raise ToolError(f"patch: cannot delete {op.path}: no such file")
                planned[str(path)] = None
            else:
                if not path.is_file():
                    raise ToolError(f"patch: cannot update {op.path}: no such file (use Add File)")
                pending = planned.get(str(path))
                current = pending if pending is not None else path.read_text()
                new, n = apply_hunks(current, op.hunks, op.path)
                notes += n
                if op.move_to:
                    planned[str(path)] = None
                    path = workspace.resolve(op.move_to)
                    touched.append(op.move_to)
                planned[str(path)] = new
            touched.append(op.path)
        # Every hunk applied in memory: now write.
        from pathlib import Path

        for p, content in planned.items():
            target = Path(p)
            if content is None:
                target.unlink(missing_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
        seen = list(dict.fromkeys(touched))
        msg = f"Patched: {', '.join(seen)}"
        return msg + ("\n" + "\n".join(notes) if notes else "")

    return Tool("apply_patch", DESCRIPTION, ApplyPatchInput, run, requires_approval=True, trusted_output=True)
