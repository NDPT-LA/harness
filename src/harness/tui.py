"""A terminal UI for the harness (`harness --tui`; extra: uv sync --extra tui).

What it adds over the plain REPL:
- type while the agent works: messages queue and run in order;
- Esc (or Ctrl-C) interrupts the running task - the model and its commands -
  and the conversation carries on;
- approvals show what will change: a coloured diff for edits, the command
  for shell calls, a warning when the conversation has read untrusted
  content; answer y / n / a (always allow this tool for the session);
- a status bar: provider and model, sensitivity level, state, queue, tokens.

The agent runs in a worker thread; the prompt stays in the main thread
(prompt_toolkit), and output is printed above it. Rendering uses rich.
"""

from __future__ import annotations

import difflib
import json
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from harness.agent import Agent, RunResult


# -- pieces that do not need a terminal (unit-tested) ---------------------------
def approval_preview(tool: str, tool_input: dict[str, Any], root: Path) -> tuple[str, str]:
    """(kind, text): kind is 'diff', 'shell' or 'json'."""
    path = tool_input.get("path") if isinstance(tool_input.get("path"), str) else None
    if tool in ("edit_file", "write_file") and path:
        target = root / path
        try:
            old = target.read_text() if target.is_file() else ""
        except (OSError, UnicodeDecodeError):
            old = ""
        if tool == "write_file":
            new = str(tool_input.get("content", ""))
        else:
            o, n = str(tool_input.get("old_string", "")), str(tool_input.get("new_string", ""))
            new = old.replace(o, n) if tool_input.get("replace_all") else old.replace(o, n, 1)
            if new == old and o not in old:
                return "json", json.dumps(tool_input, ensure_ascii=False, indent=2)
        diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                            f"a/{path}", f"b/{path}", n=2))
        return "diff", diff or "(no change)"
    if tool == "apply_patch":
        return "diff", str(tool_input.get("patch", ""))
    if tool in ("run_shell", "bg_start"):
        return "shell", str(tool_input.get("command", ""))
    return "json", json.dumps(tool_input, ensure_ascii=False, indent=2)


class LineBuffer:
    """Streamed text arrives in fragments; printing above a live prompt works
    line by line. Complete lines go out at once, the rest on flush()."""

    def __init__(self, emit: Callable[[str], None]):
        self.emit, self.buf = emit, ""

    def write(self, chunk: str) -> None:
        self.buf += chunk
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.emit(line)

    def flush(self) -> None:
        if self.buf:
            self.emit(self.buf)
            self.buf = ""


class ApprovalBroker:
    """The agent's worker thread asks; the UI thread answers."""

    def __init__(self, on_request: Callable[[str, dict, dict], None] = lambda *a: None):
        self.on_request = on_request
        self.pending: tuple[str, Future] | None = None
        self.always: set[str] = set()
        self._lock = threading.Lock()

    def ask(self, tool: str, tool_input: dict[str, Any], **kw: Any) -> bool:
        if tool in self.always and not kw.get("tainted"):
            return True
        fut: Future = Future()
        with self._lock:
            self.pending = (tool, fut)
        self.on_request(tool, tool_input, kw)
        try:
            return bool(fut.result())
        finally:
            with self._lock:
                self.pending = None

    def answer(self, text: str) -> bool:
        """Route a typed answer; False if no approval is pending."""
        with self._lock:
            pending = self.pending
        if not pending:
            return False
        tool, fut = pending
        a = text.strip().lower()
        if a in ("a", "always"):
            self.always.add(tool)
        fut.set_result(a in ("y", "yes", "a", "always"))
        return True

    def cancel(self) -> None:
        with self._lock:
            pending = self.pending
        if pending and not pending[1].done():
            pending[1].set_result(False)


class Worker:
    """Runs queued tasks one at a time on the agent."""

    def __init__(self, agent: Agent, on_done: Callable[[str, RunResult | Exception], None]):
        self.agent, self.on_done = agent, on_done
        self.tasks: queue.Queue[str | None] = queue.Queue()
        self.running: str | None = None
        self.images: dict[str, list] = {}  # task -> images attached with @path
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def submit(self, task: str) -> None:
        self.tasks.put(task)

    @property
    def queued(self) -> int:
        return self.tasks.qsize()

    def interrupt(self) -> bool:
        if self.running is None:
            return False
        self.agent.cancel()
        return True

    def stop(self) -> None:
        self.tasks.put(None)

    def _loop(self) -> None:
        while True:
            task = self.tasks.get()
            if task is None:
                return
            self.running = task
            try:
                out: RunResult | Exception = self.agent.run(task, self.images.pop(task, None))
            except Exception as exc:  # provider errors: report, keep going
                out = exc
            self.running = None
            self.on_done(task, out)


# -- the terminal app -------------------------------------------------------------
def run_tui(agent: Agent, broker: ApprovalBroker, root: Path, handle_command: Callable[[str], bool],
            sink: Any = None) -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.formatted_text import HTML
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.patch_stdout import patch_stdout
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.syntax import Syntax

    console = Console(highlight=False, soft_wrap=True)
    state: dict[str, Any] = {"tokens_in": 0, "tokens_out": 0, "kind": ""}

    text_out = LineBuffer(lambda line: console.print(line, markup=False))
    think_out = LineBuffer(lambda line: console.print(f"[dim]{line}[/dim]", markup=True))

    def on_delta(kind: str, chunk: str) -> None:
        if kind != state["kind"]:
            (think_out if state["kind"] == "thinking" else text_out).flush()
            state["kind"] = kind
            if kind == "thinking":
                console.print("[dim italic]thinking...[/dim italic]")
        (think_out if kind == "thinking" else text_out).write(chunk)

    def flush_stream() -> None:
        text_out.flush()
        think_out.flush()
        state["kind"] = ""

    def on_tool(name: str, tool_input: dict, result: str, is_error: bool) -> None:
        flush_stream()
        arg = json.dumps(tool_input, ensure_ascii=False)
        arg = arg if len(arg) <= 100 else arg[:97] + "..."
        first = (result.splitlines() or [""])[0][:90]
        mark = "[red]x[/red]" if is_error else "[green]ok[/green]"
        console.print(f"[dim]  -> {name} {arg}[/dim] {mark} [dim]{first}[/dim]", markup=True)

    def on_route(provider: Any, level: Any, reason: str) -> None:
        flush_stream()
        console.print(f"[bold cyan][route][/bold cyan] {provider.id} ({provider.model}) "
                      f"level={level} {reason}", markup=True)

    def on_request(tool: str, tool_input: dict, kw: dict) -> None:
        flush_stream()
        kind, body = approval_preview(tool, tool_input, root)
        renderable: Any = Syntax(body, {"diff": "diff", "shell": "bash"}.get(kind, "json"),
                                 theme="ansi_dark", word_wrap=True)
        notes = []
        if kw.get("risk"):
            notes.append(f"model-rated risk: {kw['risk']}")
        if kw.get("tainted"):
            notes.append(f"[bold yellow]the agent has read untrusted content (from {kw['tainted']}); "
                         f"is this what YOU asked for?[/bold yellow]")
        console.print(Panel(renderable, title=f"[bold]approve {tool}?[/bold]",
                            subtitle="  ".join(notes) or None, border_style="yellow"))
        console.print("[yellow]answer: y = yes, n = no, a = always allow this tool[/yellow]", markup=True)
        app = session.app
        if app.is_running:
            app.invalidate()

    def on_done(task: str, out: RunResult | Exception) -> None:
        flush_stream()
        if isinstance(out, Exception):
            console.print(f"[bold red][error][/bold red] {type(out).__name__}: {str(out)[:400]}", markup=True)
        else:
            state["tokens_in"] += out.usage.input_tokens + out.usage.cache_read_input_tokens
            state["tokens_out"] += out.usage.output_tokens
            if out.stop_reason == "interrupted":
                console.print("[yellow][interrupted][/yellow] stopped; the conversation continues.", markup=True)
            elif out.stop_reason != "end_turn":
                console.print(f"[yellow][{out.stop_reason}][/yellow] {out.final_text[:300]}", markup=True)
            elif out.final_text and "\n" in out.final_text.strip():
                console.print(Panel(Markdown(out.final_text), border_style="dim", title="summary"))
            console.print(f"[dim][{out.stop_reason} | {'+'.join(out.providers_used) or '-'} | "
                          f"level={out.level} | turns={out.turns}][/dim]", markup=True)
        app = session.app
        if app.is_running:
            app.invalidate()

    agent.on_delta, agent.on_tool, agent.on_route = on_delta, on_tool, on_route
    broker.on_request = on_request
    worker = Worker(agent, on_done)

    kb = KeyBindings()

    @kb.add("escape", eager=True)
    def _(event: Any) -> None:
        broker.cancel()
        if worker.interrupt():
            console.print("[yellow]interrupting...[/yellow]", markup=True)

    @kb.add("c-c")
    def _(event: Any) -> None:
        broker.cancel()
        if not worker.interrupt():
            event.app.current_buffer.reset()

    def toolbar() -> Any:
        p = agent._current or agent.router.default_provider
        status = ("<b>waiting for your approval</b>" if broker.pending else
                  f"running: {worker.running[:40]!r}" if worker.running else "idle")
        q = f" | queued {worker.queued}" if worker.queued else ""
        return HTML(f" {p.id}:{p.model} | level {agent.level} | {status}{q} | "
                    f"tokens {state['tokens_in']:,}/{state['tokens_out']:,} | Esc interrupts, Ctrl-D quits")

    def message() -> Any:
        return HTML("<ansiyellow>approve (y/n/a)&gt; </ansiyellow>") if broker.pending else HTML("<b>you&gt;</b> ")

    history = Path(".harness") / "tui_history"
    history.parent.mkdir(parents=True, exist_ok=True)
    session: PromptSession = PromptSession(message, bottom_toolbar=toolbar, key_bindings=kb,
                                           history=FileHistory(str(history)), refresh_interval=0.5)
    console.print("[bold]harness[/bold]  type a task; messages typed while it works are queued.  "
                  "/mode /level /tokens /history /fork N /checkpoints /restore N", markup=True)
    with patch_stdout(raw=True):
        while True:
            try:
                text = session.prompt().strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                continue
            if broker.answer(text):
                continue
            if not text:
                continue
            if text in ("/quit", "/exit"):
                break
            if text.startswith("/"):
                if worker.running or worker.queued:
                    console.print("[dim]commands run when the agent is idle (Esc interrupts it)[/dim]", markup=True)
                    continue
                if handle_command(text):
                    continue
            from harness.mentions import expand

            text, images, notes = expand(text, root)
            for n in notes:
                console.print(f"[dim][{n}][/dim]", markup=True)
            if images:
                worker.images[text] = images
            if worker.running or worker.queued:
                console.print(f"[dim]queued: {text[:80]}[/dim]", markup=True)
            worker.submit(text)
    broker.cancel()
    worker.interrupt()
    worker.stop()
