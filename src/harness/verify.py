"""Test gate: before the agent may finish a task in which it changed files,
run a check command; if it fails, block the finish and hand the output back.

    [verify]
    command = "python -m pytest -q"
    timeout = 300
    ok_exit_codes = [0, 5]     # pytest exits 5 when there are no tests

The difference from asking for it in the system prompt: a prompt is a request
the model may ignore (small models often do); the gate always runs. It runs
through the agent's own shell, so the sandbox applies to code the agent just
wrote, and with the same scrubbed environment as run_shell.

It only proves what the checks cover: a weak test suite passes a wrong fix.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.hooks import HookEvent, HookResult
from harness.tools.builtin import LocalShell, ShellRunner, scrubbed_env

_TAIL = 4000


def run_check(command: str, root: str | Path, shell: ShellRunner | None = None,
              timeout: int = 300) -> tuple[int, str]:
    """Run a check command in `root` through `shell`; return (exit code, output).
    Exit code -1 means it timed out."""
    root = Path(root)
    shell = shell or LocalShell()
    try:
        proc = subprocess.run(shell.argv(command, root), cwd=root,
                              env={**scrubbed_env(), **getattr(shell, "extra_env", {}), "PYTHONDONTWRITEBYTECODE": "1"},
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, f"`{command}` timed out after {timeout}s."
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def check_gate(command: str, root: str | Path, shell: ShellRunner | None = None, timeout: int = 300,
               ok_exit_codes: tuple[int, ...] = (0, 5),
               on_run: Callable[[int, str], None] | None = None) -> Callable[[HookEvent], HookResult | None]:
    """A Stop hook. Skips tasks that changed no files (questions, reviews)."""

    def gate(ev: HookEvent) -> HookResult | None:
        if not ev.files_changed:
            return None
        code, output = run_check(command, root, shell, timeout)
        if on_run:
            on_run(code, output)
        if code in ok_exit_codes:
            return None
        if len(output) > _TAIL:
            output = "...\n" + output[-_TAIL:]
        return HookResult(block=True, reason=(
            f"The checks fail: `{command}` exited {code}.\n{output}\n\n"
            "Fix the code (not the tests) and finish again."))

    return gate


def from_config(section: dict[str, Any], root: str | Path, shell: ShellRunner | None = None,
                on_run: Callable[[int, str], None] | None = None) -> Callable[[HookEvent], HookResult | None] | None:
    if not section:
        return None
    unknown = set(section) - {"command", "timeout", "ok_exit_codes"}
    if unknown or "command" not in section:
        raise ValueError(f"[verify] needs 'command' (unknown keys: {sorted(unknown)})")
    return check_gate(section["command"], root, shell, int(section.get("timeout", 300)),
                      tuple(section.get("ok_exit_codes", (0, 5))), on_run)
