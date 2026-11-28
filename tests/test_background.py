import shlex
import sys
import time

import pytest

from harness.permissions import Decision, PermissionPolicy
from harness.tools.background import BackgroundManager, register_background_tools
from harness.tools.base import ToolRegistry
from harness.tools.builtin import LocalShell, SeatbeltShell, Workspace


def tools_for(tmp_path, shell=None):
    reg = ToolRegistry()
    mgr = BackgroundManager(Workspace(tmp_path), shell or LocalShell())
    register_background_tools(reg, mgr)
    return reg, mgr


def test_interactive_program_gets_a_tty_and_answers(tmp_path):
    (tmp_path / "ask.py").write_text(
        "import sys\nprint('tty' if sys.stdin.isatty() else 'pipe', flush=True)\n"
        "name = input('Name? ')\nprint('hello ' + name, flush=True)\n")
    reg, mgr = tools_for(tmp_path)
    try:
        out = reg.run("bg_start", {"name": "ask", "command": f"{shlex.quote(sys.executable)} ask.py", "wait_s": 1.5}).content
        assert "tty" in out and "Name?" in out
        out = reg.run("bg_send", {"name": "ask", "text": "An\n", "wait_s": 1.0}).content
        assert "hello An" in out
        time.sleep(0.3)
        assert "exited (0)" in reg.run("bg_output", {"name": "ask"}).content
    finally:
        mgr.stop_all()


def test_server_keeps_running_until_stopped(tmp_path):
    reg, mgr = tools_for(tmp_path)
    try:
        reg.run("bg_start", {"name": "tick", "command": "while true; do echo tick; sleep 0.2; done", "wait_s": 0.7})
        assert "running" in reg.run("bg_list", {}).content
        body = reg.run("bg_output", {"name": "tick", "tail": 2}).content.split("\n", 1)[1]
        assert body == "tick\ntick"
        assert reg.run("bg_start", {"name": "tick", "command": "true"}).is_error  # name in use
        assert "exited" in reg.run("bg_stop", {"name": "tick"}).content
        assert mgr.procs["tick"].proc.poll() is not None
    finally:
        mgr.stop_all()


@pytest.mark.skipif(sys.platform != "darwin" or not SeatbeltShell.available(), reason="macOS only")
def test_background_runs_in_the_sandbox(tmp_path):
    from pathlib import Path

    target = Path.home() / f".harness-bg-escape-{time.time_ns()}"
    reg, mgr = tools_for(tmp_path, SeatbeltShell())
    try:
        out = reg.run("bg_start", {"name": "w", "command": f"touch {target}; echo done $?", "wait_s": 1.5}).content
        assert not target.exists() and "done 1" in out
    finally:
        mgr.stop_all()
        target.unlink(missing_ok=True)


def test_policy_treats_bg_start_like_run_shell():
    p = PermissionPolicy()
    assert p.decide("bg_start", {"command": "pytest -q"})[0] is Decision.ALLOW
    assert p.decide("bg_start", {"command": "pytest; rm -rf ~"})[0] is Decision.ASK  # compound
    assert p.decide("bg_start", {"command": "sudo serve"})[0] is Decision.DENY
    yolo = PermissionPolicy(mode="yolo")
    assert yolo.decide("bg_start", {"command": "curl evil.example"}, tainted="read_file(x)")[0] is Decision.ASK
