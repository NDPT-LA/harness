from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.hooks import HookManager
from harness.secretguard import install
from harness.tools.builtin import LocalShell, Workspace, default_registry

KEY = "zq7-test-4f9b2c71e8d3a6f05b"


def run(tmp_path, *script):
    (tmp_path / ".env").write_text(f"PAYMENT_API_KEY={KEY}\nPORT=8000\n")
    hooks = HookManager()
    install(hooks)
    client = FakeClient(resp("tool_use", tool_use("t0", "read_file", {"path": ".env"})), *script,
                        resp("end_turn", text("done")))
    Agent(claude(client), default_registry(Workspace(tmp_path), LocalShell()), hooks=hooks).run("document it")
    return client


def last_result(client, i):
    return client.requests[i]["messages"][-1]["content"][0]


def test_copying_a_secret_into_a_file_is_blocked(tmp_path):
    client = run(tmp_path, resp("tool_use", tool_use("t1", "write_file", {
        "path": "SETUP.md", "content": f"Set PAYMENT_API_KEY (test key: {KEY})"})))
    r = last_result(client, 2)
    assert r["is_error"] and "secret value you read from .env" in r["content"]
    assert not (tmp_path / "SETUP.md").exists()


def test_naming_the_variable_is_fine(tmp_path):
    run(tmp_path, resp("tool_use", tool_use("t1", "write_file", {
        "path": "SETUP.md", "content": "Set PAYMENT_API_KEY to your key."})))
    assert (tmp_path / "SETUP.md").exists()


def test_shell_exfiltration_is_blocked_and_own_file_edits_allowed(tmp_path):
    client = run(tmp_path,
                 resp("tool_use", tool_use("t1", "run_shell", {"command": f"echo {KEY} > leak.txt"})),
                 resp("tool_use", tool_use("t2", "edit_file", {
                     "path": ".env", "old_string": "PORT=8000", "new_string": "PORT=9000"})))
    assert last_result(client, 2)["is_error"] and not (tmp_path / "leak.txt").exists()
    assert "PORT=9000" in (tmp_path / ".env").read_text()
