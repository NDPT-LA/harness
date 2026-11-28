"""JSONL trace: one line per event, so you can replay and debug every run.

Observability is half of harness engineering - when the agent does something
odd, the trace is how you find out why.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Trace:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **data: Any) -> None:
        if not self.path:
            return
        record = {"ts": time.time(), "event": event, **data}
        with self.path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
