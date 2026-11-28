"""Diagnostics after every edit: syntax checks, and any LSP language server.

    edit_file(...) -> "Edited app.py: 1 replacement ..."
                      [diagnostics]
                      app.py:12:5: error: "usr" is not defined (pyright)

The sooner a model sees its mistake the cheaper it is to fix: in the same
turn, before it builds on a broken file or declares victory. Two sources,
run as a PostToolUse hook after edit_file / write_file / apply_patch:
- built-in, no dependencies: Python (compile), JSON, TOML syntax;
- language servers over LSP (pyright, typescript-language-server, gopls,
  rust-analyzer ...), configured per file extension:

      [lsp.python]
      command = ["pyright-langserver", "--stdio"]
      extensions = [".py"]

The client is deliberately small: initialize, didOpen / didChange with the
full text, then wait briefly for publishDiagnostics on that file. Servers
run on the host like hooks (you configure them); they read the workspace.
Only errors and warnings are reported, at most a few per file.
"""

from __future__ import annotations

import json
import subprocess
import threading
import tomllib
from pathlib import Path
from typing import Any

from harness.hooks import HookEvent, HookManager, HookResult

EDIT_TOOLS = r"edit_file|write_file|apply_patch"
MAX_PER_FILE = 10


def builtin_check(path: Path, text: str) -> list[str]:
    try:
        if path.suffix == ".py":
            compile(text, str(path), "exec", dont_inherit=True)
        elif path.suffix == ".json":
            json.loads(text)
        elif path.suffix == ".toml":
            tomllib.loads(text)
    except SyntaxError as exc:
        return [f"{exc.lineno or 0}:{exc.offset or 0}: error: {exc.msg} (python syntax)"]
    except json.JSONDecodeError as exc:
        return [f"{exc.lineno}:{exc.colno}: error: {exc.msg} (json syntax)"]
    except tomllib.TOMLDecodeError as exc:
        return [f"0:0: error: {exc} (toml syntax)"]
    return []


class LspClient:
    def __init__(self, name: str, command: list[str], root: Path, timeout: float = 4.0):
        self.name, self.root, self.timeout = name, root, timeout
        self.proc = subprocess.Popen(command, cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL)
        self._id = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition()
        self._responses: dict[int, Any] = {}
        self.diagnostics: dict[str, tuple[int, list[dict]]] = {}  # uri -> (update counter, items)
        self._updates = 0
        self.versions: dict[str, int] = {}
        threading.Thread(target=self._read, daemon=True).start()
        self.request("initialize", {"processId": None, "rootUri": root.resolve().as_uri(),
                                    "capabilities": {"textDocument": {"publishDiagnostics": {}}},
                                    "workspaceFolders": [{"uri": root.resolve().as_uri(), "name": root.name}]})
        self.notify("initialized", {})

    # -- framing ---------------------------------------------------------------
    def _send(self, msg: dict) -> None:
        body = json.dumps(msg).encode()
        assert self.proc.stdin is not None
        with self._lock:
            self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            self.proc.stdin.flush()

    def _read(self) -> None:
        out = self.proc.stdout
        assert out is not None
        while True:
            headers: dict[str, str] = {}
            while True:
                raw = out.readline()
                if not raw:
                    return
                line = raw.decode("ascii", "replace").strip()
                if not line:
                    break
                k, _, v = line.partition(":")
                headers[k.lower()] = v.strip()
            body = out.read(int(headers.get("content-length", "0")))
            try:
                msg = json.loads(body)
            except ValueError:
                continue
            with self._cond:
                if msg.get("method") == "textDocument/publishDiagnostics":
                    p = msg.get("params", {})
                    self._updates += 1
                    self.diagnostics[p.get("uri", "")] = (self._updates, p.get("diagnostics", []))
                elif "id" in msg and "method" not in msg:
                    self._responses[msg["id"]] = msg
                elif "id" in msg:  # a request from the server (e.g. workspace/configuration): answer null
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
                self._cond.notify_all()

    def request(self, method: str, params: dict) -> Any:
        self._id += 1
        rid = self._id
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        with self._cond:
            self._cond.wait_for(lambda: rid in self._responses, timeout=max(self.timeout, 10))
            return self._responses.pop(rid, None)

    def notify(self, method: str, params: dict) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    # -- documents ---------------------------------------------------------------
    def check(self, path: Path, text: str, language: str) -> list[dict] | None:
        uri = path.resolve().as_uri()
        with self._cond:
            seen = self.diagnostics.get(uri, (0, []))[0]
        if uri not in self.versions:
            self.versions[uri] = 1
            self.notify("textDocument/didOpen", {"textDocument": {"uri": uri, "languageId": language,
                                                                  "version": 1, "text": text}})
        else:
            self.versions[uri] += 1
            self.notify("textDocument/didChange", {"textDocument": {"uri": uri, "version": self.versions[uri]},
                                                   "contentChanges": [{"text": text}]})
            self.notify("textDocument/didSave", {"textDocument": {"uri": uri}})
        with self._cond:
            ok = self._cond.wait_for(lambda: self.diagnostics.get(uri, (0, []))[0] > seen, timeout=self.timeout)
            return self.diagnostics[uri][1] if ok else None

    def close(self) -> None:
        try:
            self.request("shutdown", {})
            self.notify("exit", {})
        except Exception:
            pass
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()


_LANG = {".py": "python", ".ts": "typescript", ".tsx": "typescriptreact", ".js": "javascript",
         ".jsx": "javascriptreact", ".go": "go", ".rs": "rust", ".java": "java", ".rb": "ruby", ".c": "c",
         ".cpp": "cpp", ".cs": "csharp", ".php": "php"}


class Diagnostics:
    def __init__(self, root: str | Path, lsp: dict[str, dict] | None = None, on_error=None):
        self.root = Path(root).resolve()
        self.specs = lsp or {}
        self.clients: dict[str, LspClient | None] = {}
        self.on_error = on_error

    def _client(self, suffix: str) -> tuple[str, LspClient] | None:
        for name, spec in self.specs.items():
            if suffix in spec.get("extensions", []):
                if name not in self.clients:
                    try:
                        self.clients[name] = LspClient(name, list(spec["command"]), self.root,
                                                       float(spec.get("timeout", 4)))
                    except (OSError, KeyError) as exc:
                        self.clients[name] = None
                        if self.on_error:
                            self.on_error(f"lsp {name}: {exc}")
                client = self.clients[name]
                return (name, client) if client else None
        return None

    def check(self, rel: str) -> list[str]:
        path = (self.root / rel).resolve()
        if self.root not in path.parents or not path.is_file():
            return []
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            return []
        found = [f"{rel}:{d}" for d in builtin_check(path, text)]
        if found:
            return found  # a syntax error: the language server would only repeat it
        got = self._client(path.suffix)
        if got:
            name, client = got
            items = client.check(path, text, _LANG.get(path.suffix, path.suffix.lstrip(".")))
            for d in (items or []):
                sev = {1: "error", 2: "warning"}.get(d.get("severity", 1))
                if not sev:
                    continue
                start = d.get("range", {}).get("start", {})
                found.append(f"{rel}:{start.get('line', 0) + 1}:{start.get('character', 0) + 1}: {sev}: "
                             f"{d.get('message', '').splitlines()[0][:200]} ({d.get('source') or name})")
        return found[:MAX_PER_FILE]

    def hook(self, ev: HookEvent) -> HookResult | None:
        if ev.is_error:
            return None
        if ev.tool_name == "apply_patch":
            first = (ev.tool_result or "").splitlines()[0] if ev.tool_result else ""
            paths = first.split(": ", 1)[1].split(", ") if ": " in first else []
        else:
            paths = [(ev.tool_input or {}).get("path", "")]
        lines = [x for p in paths if p for x in self.check(p)]
        if not lines:
            return None
        return HookResult(context="[diagnostics]\n" + "\n".join(lines))

    def install(self, hooks: HookManager) -> None:
        hooks.register("PostToolUse", self.hook, matcher=EDIT_TOOLS, name="diagnostics")

    def close(self) -> None:
        for c in self.clients.values():
            if c:
                c.close()


def from_config(raw: dict, root: Path, on_error=None) -> Diagnostics | None:
    section = raw.get("diagnostics", {})
    if not section.get("enabled", True):
        return None
    lsp = raw.get("lsp", {})
    for name, spec in lsp.items():
        unknown = set(spec) - {"command", "extensions", "timeout"}
        if unknown or "command" not in spec or "extensions" not in spec:
            raise ValueError(f"[lsp.{name}] needs command and extensions (unknown keys: {sorted(unknown)})")
    return Diagnostics(root, lsp, on_error)

