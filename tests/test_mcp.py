import sys
from pathlib import Path

import pytest

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.mcp_client import MCPServerConfig, load_mcp
from harness.sensitivity import Level
from harness.tools.base import ToolRegistry

SERVER = str(Path(__file__).parent / "fixtures" / "mcp_demo_server.py")


@pytest.fixture(scope="module")
def mcp():
    reg = ToolRegistry()
    errors = []
    mgr = load_mcp({"servers": {"demo": {"command": sys.executable, "args": [SERVER],
                                         "level": "confidential"}}}, reg, errors.append)
    assert not errors, errors
    yield mgr, reg
    mgr.close()


def test_tools_are_discovered_and_namespaced(mcp):
    _, reg = mcp
    assert {"mcp__demo__add", "mcp__demo__customer", "mcp__demo__fail"} <= set(reg.tools)
    d = reg.tools["mcp__demo__add"].definition()
    assert d["description"].startswith("[MCP demo]") and set(d["input_schema"]["properties"]) == {"a", "b"}
    assert reg.tools["mcp__demo__add"].requires_approval


def test_call_validates_and_returns(mcp):
    _, reg = mcp
    out = reg.run("mcp__demo__add", {"a": 2, "b": 3})
    assert out.content == "5" and not out.is_error and out.level == Level.CONFIDENTIAL
    bad = reg.run("mcp__demo__add", {"a": "two"})
    assert bad.is_error and "Invalid input" in bad.content
    failed = reg.run("mcp__demo__fail", {})
    assert failed.is_error and "fail" in failed.content  # the server decides how much detail to expose


def test_mcp_result_raises_conversation_level(mcp):
    _, reg = mcp
    client = FakeClient(resp("tool_use", tool_use("t1", "mcp__demo__customer", {"customer_id": "42"})))
    cloud = claude(client, clearance=Level.INTERNAL)
    result = Agent(cloud, reg).run("who is customer 42?")
    # The server is declared confidential, so the record never reaches the internal-only provider.
    assert result.stop_reason == "blocked" and result.level is Level.CONFIDENTIAL
    assert len(client.requests) == 1


def test_bad_server_config():
    with pytest.raises(ValueError):
        MCPServerConfig.from_dict("x", {"command": "a", "url": "b"})
    errors = []
    reg = ToolRegistry()
    mgr = load_mcp({"servers": {"broken": {"command": "/nonexistent/server", "timeout": 5}}}, reg, errors.append)
    assert errors and "broken" in errors[0] and reg.tools == {}
    mgr.close()
