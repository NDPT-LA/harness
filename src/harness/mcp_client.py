"""MCP client: expose tools from Model Context Protocol servers as harness tools.

    [mcp.servers.github]
    command = "npx"
    args = ["-y", "@modelcontextprotocol/server-github"]
    env = { GITHUB_TOKEN = "${GITHUB_TOKEN}" }   # ${VAR} expands from the environment
    level = "internal"       # sensitivity of everything this server returns

    [mcp.servers.docs]
    url = "https://example.com/mcp"   # streamable HTTP

Each server tool becomes `mcp__<server>__<tool>`. They all need approval like
any other tool with side effects; allow them selectively in the permission
rules (`tool = "mcp__docs__*"`, `decision = "allow"`). Results carry the
server's declared sensitivity level on top of normal content scanning.

The MCP SDK is async and the agent loop is not, so every server session
lives on one background asyncio loop; tool calls are submitted to it.
Note the trade-off Pi's author points out: each server's tool definitions
are sent with every request, so a large server costs context on every turn.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from harness.sensitivity import Level
from harness.tools.base import Tool, ToolError, ToolOutcome, ToolRegistry


@dataclass
class MCPServerConfig:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    url: str | None = None
    level: Level = Level.PUBLIC
    timeout: float = 60.0

    @classmethod
    def from_dict(cls, name: str, d: dict[str, Any]) -> MCPServerConfig:
        unknown = set(d) - {"command", "args", "env", "cwd", "url", "level", "timeout"}
        if unknown:
            raise ValueError(f"mcp server {name!r}: unknown key(s) {sorted(unknown)}")
        if bool(d.get("command")) == bool(d.get("url")):
            raise ValueError(f"mcp server {name!r}: set exactly one of command or url")
        env = {k: os.path.expandvars(v) for k, v in (d.get("env") or {}).items()} or None
        return cls(name, d.get("command"), list(d.get("args", [])), env, d.get("cwd"), d.get("url"),
                   Level.parse(d.get("level", "public")), float(d.get("timeout", 60)))


def _tool_name(server: str, tool: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp__{server}__{tool}")
    return name[:64]


@dataclass
class _Server:
    config: MCPServerConfig
    session: Any = None
    tools: list[Any] = field(default_factory=list)
    stop: asyncio.Event | None = None
    task: asyncio.Task | None = None


class MCPManager:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp", daemon=True)
        self._thread.start()
        self.servers: dict[str, _Server] = {}

    def _run(self, coro: Any, timeout: float) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    # -- connections --------------------------------------------------------
    async def _serve(self, srv: _Server, ready: asyncio.Future) -> None:
        """Own the server's async contexts for its whole life (anyio requires
        enter and exit in the same task)."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        cfg = srv.config
        try:
            async with AsyncExitStack() as stack:
                if cfg.url:
                    from mcp.client.streamable_http import streamable_http_client

                    streams = await stack.enter_async_context(streamable_http_client(cfg.url))
                else:
                    assert cfg.command, "a stdio server needs a command"
                    params = StdioServerParameters(command=cfg.command, args=cfg.args, env=cfg.env, cwd=cfg.cwd)
                    errlog = stack.enter_context(open(os.devnull, "w"))  # noqa: SIM115 - closed by the stack
                    streams = await stack.enter_async_context(stdio_client(params, errlog=errlog))
                read, write = streams[0], streams[1]
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                tools, cursor = [], None
                while True:
                    from mcp import types

                    page = await session.list_tools(
                        params=types.PaginatedRequestParams(cursor=cursor) if cursor else None)
                    tools += page.tools
                    cursor = getattr(page, "next_cursor", None)
                    if not cursor:
                        break
                srv.session, srv.tools, srv.stop = session, tools, asyncio.Event()
                ready.set_result(None)
                await srv.stop.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            elif not isinstance(exc, asyncio.CancelledError):
                raise

    def connect(self, cfg: MCPServerConfig) -> list[str]:
        """Start a server and return the names of its tools."""
        srv = _Server(cfg)

        async def start() -> None:
            ready = self._loop.create_future()
            srv.task = self._loop.create_task(self._serve(srv, ready))
            await ready

        self._run(start(), cfg.timeout)
        self.servers[cfg.name] = srv
        return [t.name for t in srv.tools]

    def close(self) -> None:
        async def stop_all() -> None:
            for srv in self.servers.values():
                if srv.stop:
                    srv.stop.set()
            await asyncio.gather(*(s.task for s in self.servers.values() if s.task), return_exceptions=True)

        try:
            self._run(stop_all(), 10)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)

    # -- tools ----------------------------------------------------------------
    def call(self, server: str, tool: str, arguments: dict[str, Any]) -> ToolOutcome:
        srv = self.servers[server]
        try:
            result = self._run(srv.session.call_tool(tool, arguments), srv.config.timeout)
        except TimeoutError:
            raise ToolError(f"MCP tool {tool} on {server} timed out after {srv.config.timeout}s")
        parts = []
        for c in getattr(result, "content", None) or []:
            if getattr(c, "type", None) == "text":
                parts.append(c.text)
            else:
                parts.append(f"[{getattr(c, 'type', 'content')} omitted]")
        structured = getattr(result, "structured_content", None)
        if structured and not parts:
            parts.append(json.dumps(structured, ensure_ascii=False))
        return ToolOutcome("\n".join(parts) or "(no content)", is_error=bool(getattr(result, "is_error", False)),
                           level=int(srv.config.level))

    def register_tools(self, registry: ToolRegistry) -> list[str]:
        names = []
        for server_name, srv in self.servers.items():
            for t in srv.tools:
                name = _tool_name(server_name, t.name)
                schema = dict(t.input_schema or {"type": "object", "properties": {}})
                schema.setdefault("type", "object")
                desc = (t.description or t.name).strip()
                registry.register(Tool(
                    name=name,
                    description=f"[MCP {server_name}] {desc}",
                    input_model=None,
                    fn=lambda args, s=server_name, n=t.name: self.call(s, n, args),
                    requires_approval=True,
                    json_schema=schema,
                ))
                names.append(name)
        return names


def load_mcp(section: dict[str, Any], registry: ToolRegistry,
             on_error: Any = None) -> MCPManager | None:
    servers = (section or {}).get("servers", {})
    if not servers:
        return None
    mgr = MCPManager()
    for name, d in servers.items():
        try:
            mgr.connect(MCPServerConfig.from_dict(name, d))
        except Exception as exc:  # one bad server should not stop the others
            if on_error:
                on_error(f"MCP server {name!r} failed to start: {type(exc).__name__}: {exc}")
    mgr.register_tools(registry)
    return mgr
