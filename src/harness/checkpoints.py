"""Checkpoints: snapshot the workspace before the agent changes it, restore later.

Like Gemini CLI, snapshots go to a *shadow* git repository outside the
workspace (.harness/checkpoints/<hash>), so the project's own git history is
never touched and it works in folders that are not git repos at all.

    before edit_file / write_file / run_shell  ->  snapshot (if anything changed)
    /checkpoints                                ->  list
    /restore N                                  ->  snapshot current state, then reset
                                                    the files to checkpoint N
Restoring is itself undoable: the state before the restore is a checkpoint.
Snapshots contain file contents (secrets too), so the store is owner-only.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from harness.hooks import HookEvent, HookResult
from harness.tools.builtin import SKIP_DIRS

MUTATING_TOOLS = ("edit_file", "write_file", "run_shell")


@dataclass
class Checkpoint:
    index: int  # 1 = newest
    sha: str
    when: float
    label: str


class Checkpointer:
    def __init__(self, workspace: str | Path, store: str | Path = ".harness/checkpoints"):
        self.workspace = Path(workspace).resolve()
        key = hashlib.sha256(str(self.workspace).encode()).hexdigest()[:16]
        self.git_dir = Path(store).resolve() / key

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        env = {**os.environ, "GIT_DIR": str(self.git_dir), "GIT_WORK_TREE": str(self.workspace),
               "GIT_AUTHOR_NAME": "harness", "GIT_AUTHOR_EMAIL": "harness@localhost",
               "GIT_COMMITTER_NAME": "harness", "GIT_COMMITTER_EMAIL": "harness@localhost"}
        return subprocess.run(["git", *args], cwd=self.workspace, env=env, capture_output=True,
                              text=True, check=check)

    def _ensure(self) -> None:
        if (self.git_dir / "HEAD").exists():
            return
        self.git_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.git_dir.parent, 0o700)
        self._git("init", "-q")
        self._git("config", "core.autocrlf", "false")
        self._git("config", "commit.gpgsign", "false")
        exclude = self.git_dir / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text("\n".join(f"{d}/" for d in sorted(SKIP_DIRS)) + "\n")

    def snapshot(self, label: str) -> str | None:
        """Commit the current workspace state. Returns the sha, or None if unchanged."""
        self._ensure()
        self._git("add", "-A")
        has_head = self._git("rev-parse", "--verify", "-q", "HEAD", check=False).returncode == 0
        if has_head and self._git("diff", "--cached", "--quiet", check=False).returncode == 0:
            return None
        self._git("commit", "-q", "--allow-empty", "-m", label)
        return self._git("rev-parse", "HEAD").stdout.strip()

    def list(self, limit: int = 30) -> list[Checkpoint]:
        if not (self.git_dir / "HEAD").exists():
            return []
        out = self._git("log", f"-n{limit}", "--format=%H%x09%ct%x09%s", check=False).stdout
        cps = []
        for i, line in enumerate(out.splitlines(), 1):
            sha, ts, label = line.split("\t", 2)
            cps.append(Checkpoint(i, sha, float(ts), label))
        return cps

    def restore(self, index: int) -> Checkpoint:
        cps = self.list(limit=max(index, 30))
        if not 1 <= index <= len(cps):
            raise ValueError(f"no checkpoint #{index} (have {len(cps)})")
        target = cps[index - 1]
        self.snapshot(f"before restore to #{index}: {target.label}")
        # Make index and work tree match the target; files that exist now but
        # not in the target are removed (they were created after it).
        self._git("read-tree", "-u", "--reset", target.sha)
        self._git("commit", "-q", "--allow-empty", "-m", f"restored: {target.label}")
        return target

    def hook(self, ev: HookEvent) -> HookResult | None:
        """PreToolUse hook: snapshot before a mutating tool runs."""
        detail = (ev.tool_input or {}).get("path") or (ev.tool_input or {}).get("command", "")
        stamp = time.strftime("%H:%M:%S")
        self.snapshot(f"{stamp} before {ev.tool_name} {str(detail)[:80]}")
        return None
