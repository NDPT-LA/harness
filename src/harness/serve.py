"""`harness-serve`: the harness as a service other programs can call.

    # MCP over stdio: an IDE or another agent spawns it and calls run_task
    harness-serve --workspace ~/code/app
    # in Claude Code / Codex / any MCP client:
    #   {"command": "harness-serve", "args": ["--workspace", "/abs/path"]}

    # HTTP JSON on localhost, bearer token required
    HARNESS_TOKEN=... harness-serve --workspace ~/code/app --http 8765
    curl -H "Authorization: Bearer $HARNESS_TOKEN" -d '{"prompt": "fix the failing test"}' \\
         http://127.0.0.1:8765/v1/tasks

Nobody is at a terminal to approve tool calls, so the permission policy runs
non-interactively: whatever would ASK is refused with a reason the model
sees (choose the mode in [permissions] - e.g. auto-edit to allow edits).
Taint rules, deny rules, the sandbox and sensitivity routing apply exactly
as in the CLI. One conversation per server; `reset` starts a new one.

HTTP binds to 127.0.0.1 only and refuses requests without the token: the
service can edit files and run commands in the workspace.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from harness.agent import Agent, AgentConfig
from harness.config import load_config
from harness.diagnostics import from_config as diagnostics_from_config
from harness.dotenv import load_dotenv
from harness.hooks import HookManager
from harness.instructions import load_instructions
from harness.permissions import PermissionPolicy
from harness.secretguard import install as install_secret_guard
from harness.tools.builtin import Workspace, default_registry, make_shell
from harness.tools.todo import TodoList, todo_tool
from harness.tools.todo import install as install_todo
from harness.trace import Trace
from harness.verify import from_config as verify_gate


def refuse(*_a: Any, **_k: Any) -> str:
    return ("Not approved: this harness runs as a service and nobody is available to approve this call. "
            "Do what you can without it, and say what needs a human.")


class Service:
    """One agent conversation behind a lock, rebuilt on reset."""

    def __init__(self, build):
        self._build = build
        self._lock = threading.Lock()
        self.agent = build()

    def run_task(self, prompt: str) -> dict[str, Any]:
        with self._lock:
            r = self.agent.run(prompt)
            return {"final_text": r.final_text, "stop_reason": r.stop_reason, "turns": r.turns,
                    "level": str(r.level), "providers": r.providers_used, "cost_usd": r.cost_usd,
                    "input_tokens": r.usage.input_tokens + r.usage.cache_read_input_tokens,
                    "output_tokens": r.usage.output_tokens}

    def reset(self) -> str:
        with self._lock:
            self.agent = self._build()
        return "new conversation started"


def build_agent(args, ask=None) -> Agent:
    """`ask(tool, input, **kw)` answers what the policy would ASK about (default: refuse)."""
    cfg = load_config(args.config)
    if args.provider:
        cfg.router.get(args.provider)
        cfg.router.default = args.provider
    root = Path(args.workspace).resolve()
    sandbox = args.sandbox or cfg.sandbox.get("mode", "auto")
    if sandbox == "docker":
        raise SystemExit("harness-serve supports sandbox auto, none, seatbelt or bubblewrap")
    try:
        shell = make_shell(sandbox, bool(cfg.sandbox.get("network", False)))
    except ValueError as exc:
        raise SystemExit(str(exc))
    tools = default_registry(Workspace(root), shell)
    hooks = HookManager.from_config(cfg.raw.get("hooks", {}), cwd=root)
    if cfg.raw.get("secrets", {}).get("guard", True):
        install_secret_guard(hooks, cfg.detector)
    diagnostics = diagnostics_from_config(cfg.raw, root)
    if diagnostics:
        diagnostics.install(hooks)
    gate = verify_gate(cfg.raw.get("verify", {}), root, shell)
    if gate:
        hooks.register("Stop", gate, name="verify")
    if cfg.raw.get("todo", {}).get("enabled", True):
        todo = TodoList()
        tools.register(todo_tool(todo))
        install_todo(hooks, todo)
    policy = PermissionPolicy.from_config(cfg.raw.get("permissions", {}))
    trace = Path("runs") / f"serve-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    return Agent(cfg.router, tools, AgentConfig(floor=cfg.floor), approver=policy.approver(ask or refuse),
                 detector=cfg.detector, trace=Trace(trace), hooks=hooks, instructions=load_instructions(root))


# -- MCP --------------------------------------------------------------------
def mcp_server(service: Service):
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("harness")

    @server.tool()
    def run_task(prompt: str) -> str:
        """Give the harness agent a task in its workspace (it can read, edit and run commands there,
        within its permission policy and sandbox). Returns its final answer and run details as JSON."""
        return json.dumps(service.run_task(prompt), ensure_ascii=False)

    @server.tool()
    def reset() -> str:
        """Forget the conversation so far and start a new one."""
        return service.reset()

    return server


# -- HTTP -------------------------------------------------------------------
def http_server(service: Service, token: str, port: int = 8765, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    if not token:
        raise ValueError("an HTTP server needs a token (HARNESS_TOKEN or --token)")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            given = self.headers.get("Authorization", "")
            if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                return self._send(401, {"error": "missing or wrong bearer token"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
            except ValueError:
                return self._send(400, {"error": "body must be JSON"})
            if self.path == "/v1/tasks":
                prompt = body.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    return self._send(400, {"error": "'prompt' (string) is required"})
                try:
                    return self._send(200, service.run_task(prompt))
                except Exception as exc:  # a provider error is the caller's answer, not a crash
                    return self._send(502, {"error": f"{type(exc).__name__}: {exc}"})
            if self.path == "/v1/reset":
                return self._send(200, {"status": service.reset()})
            return self._send(404, {"error": "POST /v1/tasks or /v1/reset"})

        def log_message(self, fmt: str, *a: Any) -> None:
            sys.stderr.write("[harness-serve] " + fmt % a + "\n")

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description="Serve the harness over MCP (stdio) or HTTP.")
    p.add_argument("--workspace", required=True)
    p.add_argument("--config", default="harness.toml")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--provider")
    p.add_argument("--sandbox", choices=["auto", "none", "seatbelt", "bubblewrap"])
    p.add_argument("--http", type=int, metavar="PORT", help="Serve HTTP JSON on 127.0.0.1:PORT instead of MCP.")
    p.add_argument("--token", help="Bearer token for HTTP (default: $HARNESS_TOKEN).")
    args = p.parse_args()
    load_dotenv(args.env_file)
    service = Service(lambda: build_agent(args))
    if args.http:
        srv = http_server(service, args.token or os.environ.get("HARNESS_TOKEN", ""), args.http)
        sys.stderr.write(f"[harness-serve] http://127.0.0.1:{args.http}  POST /v1/tasks\n")
        srv.serve_forever()
    else:
        mcp_server(service).run()  # stdio; never print to stdout here


if __name__ == "__main__":
    main()
