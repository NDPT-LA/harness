"""Background processes: dev servers, watchers, interactive programs.

    bg_start(name="web", command="npm run dev")    -> runs in the sandbox, in a PTY
    bg_output(name="web", tail=40)                 -> what it printed so far
    bg_send(name="web", text="y\\n")                -> answer a prompt
    bg_stop(name="web")

run_shell waits for a command to finish, so a server would hit its timeout
and a prompt ("Proceed? [y/N]") would hang. A background process keeps
running between turns; the agent checks on it when it needs to.

Each process gets a pseudo-terminal, so programs that only behave when
attached to a terminal (prompts, colours, line buffering) behave. It runs
through the same shell runner as run_shell - same sandbox, same scrubbed
environment - in its own process group, and every process is stopped when
the harness exits. bg_start goes through the permission policy exactly like
run_shell (the policy treats its command the same way).
"""

from __future__ import annotations

import atexit
import os
import pty
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from harness.tools.base import Tool, ToolError, ToolRegistry
from harness.tools.builtin import LocalShell, ShellRunner, Workspace, _kill_group, scrubbed_env

MAX_PROCS = 5
MAX_BUFFER = 200_000
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07|\r(?!\n)")


@dataclass
class BgProc:
    name: str
    command: str
    proc: subprocess.Popen
    master: int
    started: float
    buffer: list[str] = field(default_factory=list)
    size: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def append(self, text: str) -> None:
        with self.lock:
            self.buffer.append(text)
            self.size += len(text)
            while self.size > MAX_BUFFER and len(self.buffer) > 1:
                self.size -= len(self.buffer.pop(0))

    def text(self) -> str:
        with self.lock:
            return _ANSI.sub("", "".join(self.buffer))

    @property
    def status(self) -> str:
        code = self.proc.poll()
        return "running" if code is None else f"exited ({code})"


class BackgroundManager:
    def __init__(self, workspace: Workspace, shell: ShellRunner | None = None):
        self.ws = workspace
        self.shell = shell or LocalShell()
        self.procs: dict[str, BgProc] = {}
        atexit.register(self.stop_all)

    def start(self, name: str, command: str) -> BgProc:
        old = self.procs.get(name)
        if old and old.proc.poll() is None:
            raise ToolError(f"'{name}' is already running; stop it first or pick another name")
        if sum(p.proc.poll() is None for p in self.procs.values()) >= MAX_PROCS:
            raise ToolError(f"at most {MAX_PROCS} background processes; stop one first")
        master, slave = pty.openpty()
        env = {**scrubbed_env(), **getattr(self.shell, "extra_env", {}), "TERM": "dumb"}
        proc = subprocess.Popen(self.shell.argv(command, self.ws.root), cwd=self.ws.root, env=env,
                                stdin=slave, stdout=slave, stderr=slave, start_new_session=True)
        os.close(slave)
        bp = BgProc(name, command, proc, master, time.time())
        threading.Thread(target=self._pump, args=(bp,), daemon=True).start()
        self.procs[name] = bp
        return bp

    @staticmethod
    def _pump(bp: BgProc) -> None:
        while True:
            try:
                data = os.read(bp.master, 4096)
            except OSError:  # the other side closed (process exited)
                break
            if not data:
                break
            bp.append(data.decode("utf-8", "replace"))

    def get(self, name: str) -> BgProc:
        if name not in self.procs:
            raise ToolError(f"no background process '{name}' (have: {', '.join(self.procs) or 'none'})")
        return self.procs[name]

    def send(self, name: str, text: str) -> None:
        bp = self.get(name)
        if bp.proc.poll() is not None:
            raise ToolError(f"'{name}' has exited")
        os.write(bp.master, text.encode())

    def stop(self, name: str) -> BgProc:
        bp = self.get(name)
        if bp.proc.poll() is None:
            _kill_group(bp.proc)
        try:
            os.close(bp.master)
        except OSError:
            pass
        return bp

    def stop_all(self) -> None:
        for name in list(self.procs):
            try:
                self.stop(name)
            except ToolError:
                pass


class BgStartInput(BaseModel):
    name: str = Field(description="Short name to refer to the process, e.g. 'web'.", pattern=r"^[\w.-]{1,32}$")
    command: str = Field(description="Shell command, run in the workspace (e.g. 'npm run dev').")
    wait_s: float = Field(2.0, ge=0, le=30, description="Seconds to wait before returning the first output.")


class BgNameInput(BaseModel):
    name: str


class BgOutputInput(BaseModel):
    name: str
    tail: int = Field(60, ge=1, le=2000, description="Last N lines.")
    grep: str | None = Field(None, description="Only lines matching this regex.")


class BgSendInput(BaseModel):
    name: str
    text: str = Field(description="Text to type into the process; include '\\n' to press Enter.")
    wait_s: float = Field(1.0, ge=0, le=30)


def _tail(text: str, n: int, grep: str | None = None) -> str:
    lines = text.splitlines()
    if grep:
        try:
            rx = re.compile(grep)
        except re.error as exc:
            raise ToolError(f"bad regex: {exc}")
        lines = [ln for ln in lines if rx.search(ln)]
    return "\n".join(lines[-n:]) or "(no output yet)"


def register_background_tools(registry: ToolRegistry, manager: BackgroundManager) -> None:
    def start(args: BgStartInput) -> str:
        bp = manager.start(args.name, args.command)
        time.sleep(args.wait_s)
        return f"[{bp.name}: {bp.status}]\n{_tail(bp.text(), 40)}"

    def output(args: BgOutputInput) -> str:
        bp = manager.get(args.name)
        return f"[{bp.name}: {bp.status}, {time.time() - bp.started:.0f}s]\n{_tail(bp.text(), args.tail, args.grep)}"

    def send(args: BgSendInput) -> str:
        bp = manager.get(args.name)
        before = len(bp.text())
        manager.send(args.name, args.text)
        time.sleep(args.wait_s)
        return f"[{bp.name}: {bp.status}]\n{bp.text()[before:][-4000:] or '(no new output)'}"

    def stop(args: BgNameInput) -> str:
        bp = manager.stop(args.name)
        return f"[{bp.name}: {bp.status}]\n{_tail(bp.text(), 20)}"

    def listing(_args: BaseModel) -> str:
        return "\n".join(f"{p.name}: {p.status}  $ {p.command}" for p in manager.procs.values()) or "(none)"

    class Empty(BaseModel):
        pass

    registry.register(Tool("bg_start", "Start a long-running or interactive command in the background (servers, "
                           "watchers, programs that ask questions). It keeps running between turns.",
                           BgStartInput, start, requires_approval=True))
    registry.register(Tool("bg_output", "Recent output of a background process.", BgOutputInput, output,
                           parallel_safe=True))
    registry.register(Tool("bg_send", "Type text into a background process (e.g. answer a prompt).",
                           BgSendInput, send, requires_approval=True))
    registry.register(Tool("bg_stop", "Stop a background process and everything it started.", BgNameInput, stop,
                           trusted_output=False))
    registry.register(Tool("bg_list", "List background processes.", Empty, listing, parallel_safe=True))

