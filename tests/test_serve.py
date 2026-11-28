import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

from fakes import FakeClient, claude, resp, text

from harness.agent import Agent
from harness.mcp_client import load_mcp
from harness.permissions import PermissionPolicy
from harness.serve import Service, http_server, refuse
from harness.tools.base import ToolRegistry
from harness.tools.builtin import Workspace, default_registry


def post(port, path, body, token=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json",
                                  **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_needs_the_token_and_runs_tasks(tmp_path):
    builds = []

    def build():
        builds.append(1)
        return Agent(claude(FakeClient(resp("end_turn", text("done")))), default_registry(Workspace(tmp_path)))

    srv = http_server(Service(build), token="s3cret", port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert post(port, "/v1/tasks", {"prompt": "hi"})[0] == 401
        assert post(port, "/v1/tasks", {"prompt": "hi"}, token="wrong")[0] == 401
        code, body = post(port, "/v1/tasks", {"prompt": "hi"}, token="s3cret")
        assert code == 200 and body["final_text"] == "done" and body["stop_reason"] == "end_turn"
        assert post(port, "/v1/tasks", {}, token="s3cret")[0] == 400
        assert post(port, "/v1/reset", {}, token="s3cret")[0] == 200 and len(builds) == 2
    finally:
        srv.shutdown()


def test_http_refuses_to_start_without_token(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        http_server(Service(lambda: None), token="")


def test_non_interactive_policy_refuses_asks():
    approve = PermissionPolicy(mode="default").approver(refuse)
    verdict = approve("run_shell", {"command": "make deploy"})
    assert isinstance(verdict, str) and "nobody is available" in verdict


def test_mcp_stdio_end_to_end():
    reg, errors = ToolRegistry(), []
    fixture = str(Path(__file__).parent / "fixtures" / "serve_fake.py")
    mgr = load_mcp({"servers": {"harness": {"command": sys.executable, "args": [fixture]}}}, reg, errors.append)
    try:
        assert not errors, errors
        assert {"mcp__harness__run_task", "mcp__harness__reset"} <= set(reg.tools)
        out = reg.run("mcp__harness__run_task", {"prompt": "what is in a.txt?"})
        assert not out.is_error and json.loads(out.content)["final_text"] == "It says hello."
    finally:
        mgr.close()
