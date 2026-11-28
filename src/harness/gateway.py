"""`harness-gateway`: sensitivity routing and redaction for ANY agent.

    harness-gateway --config harness.toml --port 8787
    # Claude Code
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787 ANTHROPIC_AUTH_TOKEN=<token> claude
    # anything that speaks OpenAI (opencode, Aider, Continue, Codex with a custom provider ...)
    OPENAI_BASE_URL=http://127.0.0.1:8787/v1 OPENAI_API_KEY=<token> <tool>

An HTTP proxy that speaks the OpenAI Chat Completions and Anthropic Messages
APIs. For every request it:
1. converts the request to the harness's neutral transcript;
2. classifies all of it (system prompt, messages, tool arguments and results)
   with the same detector as the harness;
3. picks a provider with the router: the client's choice if it names a
   provider id and that provider is cleared, otherwise the routing order -
   a cloud model for public data, a local one for secrets, or a cloud model
   with masking where redaction is configured. Nothing cleared: 403;
4. calls it (masking on the way out, restoring on the way back - streamed
   text included, with placeholders split across chunks held back);
5. answers in the client's own format, streaming if asked.

So a Claude Code session that reads a .env file is answered by the local
model from that request on, without Claude Code knowing. Each request is
classified on its own: a client resends the whole conversation every time,
so anything sensitive in it is seen again.

Response headers say what happened: x-harness-provider, x-harness-level.
Binds to 127.0.0.1; with --token (or HARNESS_GATEWAY_TOKEN) requests must
carry it as a bearer token or x-api-key.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from harness.gateway_formats import (
    AnthropicStream,
    OpenAIStream,
    Request,
    TurnCache,
    anthropic_response,
    openai_response,
    parse_anthropic,
    parse_openai,
)
from harness.redaction import StreamRehydrator
from harness.router import NoProviderCleared, Router
from harness.sensitivity import Detector, Level
from harness.transcript import UserMessage


class Gateway:
    def __init__(self, router: Router, detector: Detector, floor: Level = Level.PUBLIC,
                 log: Callable[[str], None] = lambda m: print(m, file=sys.stderr),
                 image_level: Level = Level.INTERNAL):
        self.router, self.detector, self.floor, self.log = router, detector, floor, log
        self.image_level = image_level  # images cannot be scanned: at least this, and unmaskable
        self.cache = TurnCache()

    def classify(self, req: Request) -> tuple[Level, Level, list[str]]:
        level = residual = self.floor
        rules: set[str] = set()
        for text in [req.system, *req.texts]:
            if not text:
                continue
            lv, res, findings = self.detector.classify_split(text)
            level, residual = max(level, lv), max(residual, res)
            rules.update(f.rule for f in findings)
        if any(isinstance(m, UserMessage) and m.images for m in req.transcript):
            level, residual = max(level, self.image_level), max(residual, self.image_level)
            rules.add("image")
        return level, residual, sorted(rules)

    def route(self, req: Request) -> tuple[Any, Level, list[str]]:
        level, residual, rules = self.classify(req)
        wanted = next((p for p in self.router.providers if p.id == req.model), None)
        if wanted is not None and Router.cleared(wanted, level, residual):
            return wanted, level, rules
        return self.router.select(level, residual), level, rules

    def complete(self, req: Request, on_text: Callable[[str], None] | None = None) -> tuple[Any, Any, Level]:
        provider, level, rules = self.route(req)
        hydrate = StreamRehydrator(provider.redactor) if getattr(provider, "redacts", False) else None

        def on_delta(kind: str, chunk: str) -> None:
            if kind != "text" or on_text is None:
                return  # thinking is not forwarded
            on_text(hydrate.feed(chunk) if hydrate else chunk)

        start = time.time()
        turn = provider.complete(req.system, req.tools, req.transcript, on_delta if on_text else None)
        if hydrate and on_text:
            on_text(hydrate.flush())
        self.cache.put(turn, provider.id)
        self.log(f"[gateway] {provider.id}:{provider.model} level={level}"
                 f"{' masked' if hydrate else ''} rules={','.join(rules) or '-'} "
                 f"in={turn.usage.input_tokens} out={turn.usage.output_tokens} {time.time() - start:.1f}s")
        return provider, turn, level


def make_server(gw: Gateway, port: int = 8787, host: str = "127.0.0.1", token: str = "") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def _authorized(self) -> bool:
            if not token:
                return True
            given = (self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
                     or self.headers.get("x-api-key", "").strip())
            return hmac.compare_digest(given.encode(), token.encode())

        def _json(self, code: int, body: dict, extra: dict[str, str] | None = None) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _error(self, anthropic: bool, code: int, kind: str, message: str) -> None:
            if anthropic:
                self._json(code, {"type": "error", "error": {"type": kind, "message": message}})
            else:
                self._json(code, {"error": {"message": message, "type": kind, "code": code}})

        def do_GET(self) -> None:
            if not self._authorized():
                return self._error(False, 401, "authentication_error", "missing or wrong token")
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [
                    {"id": p.id, "object": "model", "owned_by": "harness", "display_name": f"{p.id} ({p.model})"}
                    for p in gw.router.providers]})
            self._error(False, 404, "not_found", "unknown path")

        def do_POST(self) -> None:
            path = self.path.split("?")[0].rstrip("/")
            anthropic = path.endswith("/messages") or path.endswith("/messages/count_tokens")
            if not self._authorized():
                return self._error(anthropic, 401, "authentication_error", "missing or wrong token")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0) or 0)) or b"{}")
            except ValueError:
                return self._error(anthropic, 400, "invalid_request_error", "body must be JSON")
            if path.endswith("/messages/count_tokens"):  # a rough estimate; clients only use it to budget
                req = parse_anthropic(body, gw.cache)
                n = sum(len(t) for t in [req.system, *req.texts]) // 4
                return self._json(200, {"input_tokens": n})
            if path.endswith("/chat/completions"):
                req, fmt = parse_openai(body, gw.cache), "openai"
            elif path.endswith("/messages"):
                req, fmt = parse_anthropic(body, gw.cache), "anthropic"
            else:
                return self._error(anthropic, 404, "not_found", "POST /v1/chat/completions or /v1/messages")
            try:
                provider, level, _ = gw.route(req)
            except NoProviderCleared as exc:
                return self._error(anthropic, 403, "permission_error", f"harness gateway: {exc}")
            headers = {"x-harness-provider": f"{provider.id}:{provider.model}", "x-harness-level": str(level)}
            if not req.stream:
                try:
                    provider, turn, _ = gw.complete(req)
                except NoProviderCleared as exc:
                    return self._error(anthropic, 403, "permission_error", f"harness gateway: {exc}")
                except Exception as exc:
                    return self._error(anthropic, 502, "api_error", f"{type(exc).__name__}: {exc}")
                model = f"{provider.id}:{provider.model}"
                return self._json(200, anthropic_response(turn, model) if fmt == "anthropic"
                                  else openai_response(turn, model), headers)
            # Streaming: server-sent events, connection closed at the end.
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.close_connection = True
            model = f"{provider.id}:{provider.model}"
            stream: AnthropicStream | OpenAIStream = (AnthropicStream(model) if fmt == "anthropic"
                                                      else OpenAIStream(model))

            def write(s: str) -> None:
                if s:
                    self.wfile.write(s.encode())
                    self.wfile.flush()

            write(stream.start())
            try:
                _, turn, _ = gw.complete(req, lambda t: write(stream.text(t)))
                write(stream.end(turn))
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                err = {"type": "error", "error": {"type": "api_error", "message": f"{type(exc).__name__}: {exc}"}}
                write(f"event: error\ndata: {json.dumps(err)}\n\n" if fmt == "anthropic"
                      else f"data: {json.dumps({'error': err['error']})}\n\n")

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    p = argparse.ArgumentParser(description="Sensitivity-routing gateway for OpenAI and Anthropic clients.")
    p.add_argument("--config", default="harness.toml")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--token", help="Required bearer token / x-api-key (default: $HARNESS_GATEWAY_TOKEN).")
    args = p.parse_args()
    from harness.config import load_config
    from harness.dotenv import load_dotenv

    load_dotenv(args.env_file)
    cfg = load_config(args.config)
    gw = Gateway(cfg.router, cfg.detector, cfg.floor)
    token = args.token or os.environ.get("HARNESS_GATEWAY_TOKEN", "")
    srv = make_server(gw, args.port, token=token)
    providers = ", ".join(f"{pr.id}:{pr.model}({pr.clearance})" for pr in cfg.router.providers)
    print(f"[gateway] http://127.0.0.1:{args.port}  providers: {providers}"
          f"{'' if token else '  (no token: any local process can use it)'}", file=sys.stderr)
    srv.serve_forever()


if __name__ == "__main__":
    main()
