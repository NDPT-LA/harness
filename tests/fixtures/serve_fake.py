"""harness-serve's MCP server around a scripted agent (no model needed)."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # tests/ for fakes

from fakes import FakeClient, claude, resp, text, tool_use  # noqa: E402

from harness.agent import Agent  # noqa: E402
from harness.serve import Service, mcp_server  # noqa: E402
from harness.tools.builtin import Workspace, default_registry  # noqa: E402

ws = Path(tempfile.mkdtemp())
(ws / "a.txt").write_text("hello")


def build():
    client = FakeClient(resp("tool_use", tool_use("t1", "read_file", {"path": "a.txt"})),
                        resp("end_turn", text("It says hello.")))
    return Agent(claude(client), default_registry(Workspace(ws)))


mcp_server(Service(build)).run()
