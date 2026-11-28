"""Session persistence: an append-only JSONL event log per session.

Like OpenHands' EventLog and Codex's rollout files: every message appended to
the transcript is also appended to disk, so a crashed or closed session can
be resumed exactly where it stopped. One line per event:

    {"type": "meta", ...}              once, at the start
    {"type": "message", "message": {...}}
    {"type": "level", "level": 3, "reason": "..."}

Session files hold the full conversation, secrets included, so they are
written with owner-only permissions and live under .harness/ (gitignored).
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.sensitivity import Level
from harness.transcript import Message, message_from_dict, message_to_dict


class SessionWriter:
    """The file is created on the first message, so sessions where nothing
    happened leave nothing behind."""

    def __init__(self, path: Path):
        self.path = path
        self.id = path.stem
        self._lock = threading.Lock()
        self._pending_meta: dict[str, Any] | None = None

    def _ensure_file(self) -> None:
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            os.close(fd)

    def _write(self, event: dict[str, Any]) -> None:
        if self._pending_meta is not None:
            meta, self._pending_meta = self._pending_meta, None
            self._write(meta)
        self._ensure_file()
        line = json.dumps({"ts": time.time(), **event}, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())  # survive a crash right after the call

    def meta(self, **data: Any) -> None:
        self._pending_meta = {"type": "meta", **data}  # written with the first message

    def message(self, m: Message) -> None:
        self._write({"type": "message", "message": message_to_dict(m)})

    def level(self, level: Level, reason: str, residual: Level | None = None) -> None:
        self._write({"type": "level", "level": int(level), "reason": reason,
                     "residual": int(level if residual is None else residual)})


@dataclass
class SessionData:
    id: str
    meta: dict[str, Any]
    transcript: list[Message]
    level: Level
    level_reason: str
    residual: Level = Level.PUBLIC  # the part of the level masking cannot remove


@dataclass
class SessionInfo:
    id: str
    path: Path
    modified: float
    title: str
    messages: int


class SessionStore:
    def __init__(self, directory: str | Path = ".harness/sessions"):
        self.dir = Path(directory)

    def create(self, **meta: Any) -> SessionWriter:
        sid = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        writer = SessionWriter(self.dir / f"{sid}.jsonl")
        writer.meta(**meta)
        return writer

    def path(self, session_id: str) -> Path:
        if session_id == "last":
            sessions = self.list()
            if not sessions:
                raise FileNotFoundError("no sessions yet")
            return sessions[0].path
        p = self.dir / f"{session_id}.jsonl"
        if not p.exists():
            matches = sorted(self.dir.glob(f"{session_id}*.jsonl"))
            if len(matches) != 1:
                raise FileNotFoundError(f"no unique session matching {session_id!r}")
            p = matches[0]
        return p

    def load(self, session_id: str) -> SessionData:
        path = self.path(session_id)
        meta: dict[str, Any] = {}
        transcript: list[Message] = []
        level, reason, residual = Level.PUBLIC, "resumed", Level.PUBLIC
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                break  # a torn last line from a crash: keep everything before it
            if ev["type"] == "meta":
                meta = ev
            elif ev["type"] == "message":
                m = message_from_dict(ev["message"])
                transcript.append(m)
                level = max(level, m.level)
            elif ev["type"] == "level":
                if ev["level"] >= level:
                    level, reason = Level(ev["level"]), ev.get("reason", reason)
                # Older logs have no residual: assume nothing can be masked.
                residual = max(residual, Level(ev.get("residual", ev["level"])))
        return SessionData(path.stem, meta, transcript, level, reason, residual)

    def fork(self, transcript: list[Message], upto: int, level: Level, residual: Level,
             **meta: Any) -> SessionWriter:
        """A new session holding transcript[:upto]; the source is untouched.
        The branch keeps the source's level: what was seen stays seen, even
        if the part that raised it is cut off (it may have been summarised
        into earlier messages, or influenced them)."""
        writer = self.create(**meta)
        for m in transcript[:upto]:
            writer.message(m)
        writer.level(level, f"forked from {meta.get('forked_from', '?')}", residual)
        return writer

    def writer_for(self, session_id: str) -> SessionWriter:
        return SessionWriter(self.path(session_id))

    def list(self) -> list[SessionInfo]:
        out = []
        for p in self.dir.glob("*.jsonl"):
            title, count = "", 0
            with p.open() as f:
                for line in f:
                    if '"type": "message"' not in line:
                        continue
                    count += 1
                    if not title:
                        try:
                            msg = json.loads(line)["message"]
                            title = (msg.get("text") or "")[:60].replace("\n", " ")
                        except (json.JSONDecodeError, KeyError):
                            pass
            out.append(SessionInfo(p.stem, p, p.stat().st_mtime, title, count))
        return sorted(out, key=lambda s: s.modified, reverse=True)
