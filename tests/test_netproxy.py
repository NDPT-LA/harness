import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from harness.netproxy import EgressProxy, host_allowed
from harness.tools.builtin import SeatbeltShell, scrubbed_env


def test_host_patterns():
    pats = ["pypi.org", "*.pythonhosted.org"]
    assert host_allowed("PyPI.org", pats) and host_allowed("files.pythonhosted.org", pats)
    assert not host_allowed("evil.example", pats) and not host_allowed("pypi.org.evil.example", pats)


@pytest.fixture
def origin():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"hello from origin")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def curl(proxy, url):
    return subprocess.run(["curl", "-s", "-m", "5", "-x", proxy.url, url], capture_output=True, text=True)


def test_proxy_allows_listed_and_blocks_others(origin):
    proxy = EgressProxy(["127.0.0.1"]).start()
    try:
        assert curl(proxy, f"http://127.0.0.1:{origin}/").stdout == "hello from origin"
        blocked = curl(proxy, "http://evil.example/")
        assert "not in the sandbox allow_hosts" in blocked.stdout
        assert [(e.host, e.allowed) for e in proxy.log] == [("127.0.0.1", True), ("evil.example", False)]
    finally:
        proxy.stop()


@pytest.mark.skipif(sys.platform != "darwin" or not SeatbeltShell.available(), reason="macOS only")
def test_seatbelt_only_reaches_the_proxy(origin, tmp_path):
    proxy = EgressProxy(["127.0.0.1"]).start()
    try:
        sh = SeatbeltShell(proxy=proxy)
        env = {**scrubbed_env(), **sh.extra_env}

        def run(cmd):
            return subprocess.run(sh.argv(cmd, tmp_path), cwd=tmp_path, env=env, capture_output=True, text=True)

        via_proxy = run(f"curl -s -m 5 http://127.0.0.1:{origin}/")  # uses HTTP_PROXY from env
        assert via_proxy.stdout == "hello from origin"
        direct = run(f"curl -s -m 5 --noproxy '*' http://127.0.0.1:{origin}/")
        assert direct.returncode != 0 and "hello" not in direct.stdout  # kernel refuses the direct connection
        assert "not in the sandbox" in run("curl -s -m 5 http://example.com/").stdout
    finally:
        proxy.stop()
