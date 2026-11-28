"""Agent Client Protocol (ACP): run the harness inside an editor.

    # Zed, settings.json
    "agent_servers": {
      "harness": {"command": "harness-acp", "args": ["--config", "/abs/path/harness.toml"]}
    }

The editor starts this process and speaks JSON-RPC 2.0 over stdio, one JSON
message per line (ACP v1). The editor owns the UI - the chat, diffs, the
Allow/Reject buttons - and the harness owns the loop, routing, sandbox and
policy. Mapping:

    initialize                 -> protocol version 1, text + embedded resources
    session/new {cwd}          -> a new Agent whose workspace is cwd
    session/prompt             -> Agent.run; streamed back as session/update:
                                    agent_message_chunk / agent_thought_chunk
                                    tool_call (with a diff for edits) / tool_call_update
                                    plan (from todo_write)
    session/request_permission <- every call the policy would ASK about
                                  (allow once / allow always for this tool / reject)
    session/cancel             -> Agent.cancel(); the prompt ends with "cancelled"

Files are read and written on disk directly (not through fs/* client
methods), so unsaved editor buffers are not seen. Nothing but ACP messages
is ever written to stdout; diagnostics go to stderr.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import traceback
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import IO, Any

from harness.agent import Agent, RunResult
from harness.hooks import HookEvent, HookResult

PROTOCOL_VERSION = 1
KINDS = {"read_file": "read", "list_dir": "read", "read_output": "read", "repo_map": "read",
         "grep": "search", "glob": "search", "semantic_search": "search",
         "edit_file": "edit", "write_file": "edit", "apply_patch": "edit", "apply_changes": "edit",
         "run_shell": "execute", "bg_start": "execute", "bg_send": "execute", "bg_stop": "execute",
         "delegate": "think", "delegate_edit": "think", "todo_write": "think"}
STOP = {"end_turn": "end_turn", "max_tokens": "max_tokens", "max_turns": "max_turn_requests",
        "refusal": "refusal", "interrupted": "cancelled"}

# make_agent(cwd, approver, on_delta, hooks_setup) -> Agent
AgentFactory = Callable[[Path, Callable[..., Any], Callable[[str, str], None], Callable[[Any], None]], Agent]


class Connection:
    """Newline-delimited JSON-RPC over a pair of streams, both directions."""

    def __init__(self, inp: IO[str], out: IO[str]):
        self.inp, self.out = inp, out
        self._write_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._pending: dict[int, Future] = {}

    def send(self, msg: dict) -> None:
        line = json.dumps({"jsonrpc": "2.0", **msg}, ensure_ascii=False)
        with self._write_lock:
            self.out.write(line + "\n")
            self.out.flush()

    def notify(self, method: str, params: dict) -> None:
        self.send({"method": method, "params": params})

    def request(self, method: str, params: dict, timeout: float | None = None) -> Any:
        rid = next(self._ids)
        fut: Future = Future()
        self._pending[rid] = fut
        self.send({"id": rid, "method": method, "params": params})
        return fut.result(timeout)

    def resolve(self, msg: dict) -> None:
        fut = self._pending.pop(msg.get("id"), None)  # type: ignore[arg-type]
        if fut is None:
            return
        if "error" in msg:
            fut.set_exception(RuntimeError(str(msg["error"])))
        else:
            fut.set_result(msg.get("result"))


class Session:
    def __init__(self, sid: str, server: AcpServer, cwd: Path):
        self.id, self.server, self.cwd = sid, server, cwd
        self.always_allow: set[str] = set()
        self._calls: dict[str, str] = {}  # (tool, input) -> toolCallId
        self._ids = itertools.count(1)
        self.agent = server.make_agent(cwd, self.approve, self.delta, self.install_hooks)

    # -- updates -------------------------------------------------------------
    def update(self, payload: dict) -> None:
        self.server.conn.notify("session/update", {"sessionId": self.id, "update": payload})

    def delta(self, kind: str, chunk: str) -> None:
        tag = "agent_thought_chunk" if kind == "thinking" else "agent_message_chunk"
        self.update({"sessionUpdate": tag, "content": {"type": "text", "text": chunk}})

    def _key(self, name: str, tool_input: dict) -> str:
        return json.dumps([name, tool_input], sort_keys=True, default=str)

    def _call_id(self, name: str, tool_input: dict, create: bool = True) -> str | None:
        key = self._key(name, tool_input)
        if key not in self._calls and create:
            self._calls[key] = f"call_{next(self._ids)}"
        return self._calls.get(key)

    def _abs(self, rel: str) -> str:
        return str((self.cwd / rel).resolve())

    def describe(self, name: str, tool_input: dict, cid: str) -> dict:
        """A ToolCall for the editor: title, kind, locations, and a diff for edits."""
        path = tool_input.get("path") if isinstance(tool_input.get("path"), str) else None
        title = {"run_shell": f"Run `{str(tool_input.get('command', ''))[:80]}`",
                 "bg_start": f"Start `{str(tool_input.get('command', ''))[:80]}`"}.get(
            name, f"{name} {path}" if path else name)
        call: dict[str, Any] = {"toolCallId": cid, "title": title, "kind": KINDS.get(name, "other"),
                                "rawInput": tool_input}
        if path:
            call["locations"] = [{"path": self._abs(path)}]
        diff = self._diff(name, tool_input, path)
        if diff:
            call["content"] = [diff]
        return call

    def _diff(self, name: str, tool_input: dict, path: str | None) -> dict | None:
        if name not in ("edit_file", "write_file") or not path:
            return None
        p = self.cwd / path
        try:
            old = p.read_text() if p.is_file() else None
        except (OSError, UnicodeDecodeError):
            return None
        if name == "write_file":
            new = str(tool_input.get("content", ""))
        elif old is None:
            return None
        else:
            o, n = str(tool_input.get("old_string", "")), str(tool_input.get("new_string", ""))
            new = old.replace(o, n) if tool_input.get("replace_all") else old.replace(o, n, 1)
        return {"type": "diff", "path": self._abs(path), "oldText": old, "newText": new}

    # -- permission ------------------------------------------------------------
    def approve(self, name: str, tool_input: dict, **_: Any) -> bool | str:
        if name in self.always_allow:
            return True
        cid = self._call_id(name, tool_input)
        assert cid is not None
        call = self.describe(name, tool_input, cid)
        self.update({"sessionUpdate": "tool_call", **call, "status": "pending"})
        options = [{"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                   {"optionId": "always", "name": f"Always allow {name}", "kind": "allow_always"},
                   {"optionId": "reject", "name": "Reject", "kind": "reject_once"}]
        try:
            res = self.server.conn.request("session/request_permission",
                                           {"sessionId": self.id, "toolCall": call, "options": options})
        except Exception as exc:  # the editor went away or errored: never treat that as approval
            return f"Not approved (permission request failed: {exc})."
        outcome = (res or {}).get("outcome", {})
        chosen = outcome.get("optionId") if outcome.get("outcome") == "selected" else None
        if chosen == "always":
            self.always_allow.add(name)
        if chosen in ("allow", "always"):
            return True
        self.update({"sessionUpdate": "tool_call_update", "toolCallId": cid, "status": "failed"})
        return "The user rejected this call in the editor."

    # -- hooks: tool start / end ---------------------------------------------------
    def install_hooks(self, hooks: Any) -> None:
        hooks.register("PreToolUse", self._pre, name="acp-tool-start")
        hooks.register("PostToolUse", self._post, name="acp-tool-end")

    def _pre(self, ev: HookEvent) -> HookResult | None:
        name, tool_input = ev.tool_name or "", ev.tool_input or {}
        existing = self._call_id(name, tool_input, create=False)
        cid = existing or self._call_id(name, tool_input)
        assert cid is not None
        if existing:
            self.update({"sessionUpdate": "tool_call_update", "toolCallId": cid, "status": "in_progress"})
        else:
            self.update({"sessionUpdate": "tool_call", **self.describe(name, tool_input, cid),
                         "status": "in_progress"})
        return None

    def _post(self, ev: HookEvent) -> HookResult | None:
        name, tool_input = ev.tool_name or "", ev.tool_input or {}
        cid = self._calls.pop(self._key(name, tool_input), None)
        if cid is None:
            return None
        text = ev.tool_result or ""
        self.update({"sessionUpdate": "tool_call_update", "toolCallId": cid,
                     "status": "failed" if ev.is_error else "completed",
                     "content": [{"type": "content", "content": {"type": "text", "text": text[:8000]}}]})
        if name == "todo_write" and not ev.is_error:
            self._plan(tool_input)
        return None

    def _plan(self, tool_input: dict) -> None:
        status = {"pending": "pending", "in_progress": "in_progress", "done": "completed", "dropped": "completed"}
        entries = [{"content": str(i.get("text", "")), "priority": "medium",
                    "status": status.get(str(i.get("status", "pending")), "pending")}
                   for i in tool_input.get("items", []) if isinstance(i, dict)]
        self.update({"sessionUpdate": "plan", "entries": entries})

    # -- prompt ------------------------------------------------------------------
    def prompt(self, blocks: list[dict]) -> dict:
        from harness.transcript import Image

        parts, images = [], []
        for b in blocks:
            t = b.get("type")
            if t == "text":
                parts.append(b.get("text", ""))
            elif t == "resource_link":
                parts.append(f"[file: {b.get('uri', '')}]")
            elif t == "image" and b.get("data") and b.get("mimeType"):
                images.append(Image(str(b["mimeType"]), str(b["data"]), str(b.get("uri") or "editor image")))
            elif t == "resource":
                r = b.get("resource", {})
                if "text" in r:
                    parts.append(f'<file uri="{r.get("uri", "")}">\n{r["text"]}\n</file>')
        result: RunResult = self.agent.run("\n\n".join(p for p in parts if p), images)
        stop = STOP.get(result.stop_reason)
        if stop is None:  # blocked, stuck, blocked_by_hook ...: tell the user why, end the turn
            self.delta("text", f"\n\n[{result.stop_reason}] {result.final_text}")
            stop = "end_turn"
        return {"stopReason": stop}


class AcpServer:
    def __init__(self, make_agent: AgentFactory, inp: IO[str] = sys.stdin, out: IO[str] = sys.stdout,
                 name: str = "harness", version: str = "0.1.0"):
        self.make_agent = make_agent
        self.conn = Connection(inp, out)
        self.sessions: dict[str, Session] = {}
        self.info = {"name": name, "title": "Harness", "version": version}
        self._sid = itertools.count(1)

    def serve(self) -> None:
        for line in self.conn.inp:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.conn.send({"id": None, "error": {"code": -32700, "message": "parse error"}})
                continue
            if "method" not in msg:
                self.conn.resolve(msg)  # a response to one of our requests
                continue
            if msg["method"] == "session/prompt":  # long-running: do not block the reader
                threading.Thread(target=self._handle, args=(msg,), daemon=True).start()
            else:
                self._handle(msg)

    def _handle(self, msg: dict) -> None:
        method, params, rid = msg["method"], msg.get("params") or {}, msg.get("id")
        try:
            result = self.dispatch(method, params)
        except KeyError as exc:
            if rid is not None:
                self.conn.send({"id": rid, "error": {"code": -32602, "message": f"unknown session or field: {exc}"}})
            return
        except NotImplementedError:
            if rid is not None:
                self.conn.send({"id": rid, "error": {"code": -32601, "message": f"method not found: {method}"}})
            return
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if rid is not None:
                self.conn.send({"id": rid, "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}})
            return
        if rid is not None:
            self.conn.send({"id": rid, "result": result})

    def dispatch(self, method: str, p: dict) -> Any:
        if method == "initialize":
            return {"protocolVersion": PROTOCOL_VERSION,
                    "agentCapabilities": {"loadSession": False,
                                          "promptCapabilities": {"image": True, "audio": False,
                                                                 "embeddedContext": True},
                                          "mcpCapabilities": {"http": False, "sse": False}},
                    "agentInfo": self.info, "authMethods": []}
        if method == "session/new":
            cwd = Path(p["cwd"])
            if not cwd.is_absolute():
                raise ValueError("cwd must be an absolute path")
            sid = f"sess_{next(self._sid)}"
            self.sessions[sid] = Session(sid, self, cwd)
            return {"sessionId": sid}
        if method == "session/prompt":
            return self.sessions[p["sessionId"]].prompt(p.get("prompt", []))
        if method == "session/cancel":
            s = self.sessions.get(p.get("sessionId", ""))
            if s:
                s.agent.cancel()
            return None
        if method == "authenticate":
            return {}
        raise NotImplementedError(method)


def config_factory(args: argparse.Namespace) -> AgentFactory:
    """Agents built from harness.toml like harness-serve's, with the editor as approver."""
    from harness.serve import build_agent

    def make(cwd: Path, approver: Callable[..., Any], on_delta: Callable[[str, str], None],
             install: Callable[[Any], None]) -> Agent:
        ns = argparse.Namespace(**{**vars(args), "workspace": str(cwd)})
        agent = build_agent(ns, ask=approver)
        agent.on_delta = on_delta
        install(agent.hooks)
        return agent

    return make


def main() -> None:
    p = argparse.ArgumentParser(description="Run the harness as an ACP agent (for Zed and other editors).")
    p.add_argument("--config", default="harness.toml")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--provider")
    p.add_argument("--sandbox", choices=["auto", "none", "seatbelt", "bubblewrap"])
    args = p.parse_args()
    from harness.dotenv import load_dotenv

    load_dotenv(args.env_file)
    AcpServer(config_factory(args)).serve()


if __name__ == "__main__":
    main()
