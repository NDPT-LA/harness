"""`@path` mentions in a task: attach files without asking the model to read them.

    you> why does this fail? @screenshots/error.png @src/app.py

- an image (png, jpg, gif, webp; up to 5 MB) becomes an Image on the user
  message - the model sees it, if it can take images;
- a text file is inlined in the task as <file path="..."> ... </file> (up
  to 100 KB), so it is classified by content *and* by its path, exactly as
  if a tool had read it;
- anything else, or a path that does not exist, is left as typed.

Relative paths are resolved from the workspace; `~` and absolute paths are
allowed too (a screenshot usually lives outside the project) - the user
typed them. Mention sensitivity is enforced by the agent: images raise the
level to at least AgentConfig.image_level, and both kinds go through the
path rules.
"""

from __future__ import annotations

import base64
import re
from pathlib import Path

from harness.transcript import Image

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
               ".webp": "image/webp"}
MAX_IMAGE = 5 * 1024 * 1024
MAX_TEXT = 100_000
_MENTION = re.compile(r"(?<!\S)@((?:~|\.{1,2})?/?[\w.\-/~]+)")


def expand(task: str, root: str | Path) -> tuple[str, list[Image], list[str]]:
    """(task with text files inlined, images, notes for the user)."""
    root = Path(root)
    images: list[Image] = []
    files: list[str] = []
    notes: list[str] = []
    seen: set[Path] = set()
    for m in _MENTION.finditer(task):
        raw = m.group(1).rstrip(".,;:)")
        p = Path(raw).expanduser()
        p = p if p.is_absolute() else root / p
        try:
            p = p.resolve()
        except OSError:
            continue
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        shown = str(p.relative_to(root.resolve())) if root.resolve() in p.parents else str(p)
        size = p.stat().st_size
        if p.suffix.lower() in IMAGE_TYPES:
            if size > MAX_IMAGE:
                notes.append(f"{raw}: image larger than 5 MB, not attached")
                continue
            images.append(Image(IMAGE_TYPES[p.suffix.lower()], base64.b64encode(p.read_bytes()).decode(), shown))
            notes.append(f"attached image {shown}")
            continue
        if size > MAX_TEXT:
            notes.append(f"{raw}: larger than 100 KB, not inlined (ask the agent to read it)")
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        files.append(f'<file path="{shown}">\n{text.rstrip(chr(10))}\n</file>')
        notes.append(f"attached {shown}")
    if files:
        task = task + "\n\n" + "\n\n".join(files)
    return task, images, notes


def text_paths(task: str) -> list[str]:
    """Paths of inlined files, for path-based classification."""
    return re.findall(r'<file path="([^"]+)">', task)
