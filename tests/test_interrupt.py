import os
import time

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.tools.builtin import LocalShell, Workspace, default_registry, run_process


def test_ctrl_c_during_a_tool_leaves_a_valid_transcript(tmp_path):
    tools = default_registry(Workspace(tmp_path))

    def boom(_args):
        raise KeyboardInterrupt

    tools.tools["list_dir"].fn = boom
    client = FakeClient(resp("tool_use", tool_use("t1", "list_dir", {})), resp("end_turn", text("ok")))
    agent = Agent(claude(client), tools)
    r = agent.run("look around")
    assert r.stop_reason == "interrupted"
    results = agent.transcript[-1].results
    assert results[0].tool_call_id == "t1" and results[0].is_error
    agent.run("now just say ok")  # the next request is valid and carries a note
    msgs = client.requests[-1]["messages"]
    assert "interrupted your last task" in str(msgs[-1]["content"])


def test_timeout_kills_the_whole_process_group(tmp_path):
    marker = tmp_path / "still-running"
    # The child outlives sh unless the whole group is killed.
    code, out, _ = run_process(["/bin/sh", "-c", f"(sleep 3; touch {marker}) & echo started; wait"],
                               tmp_path, dict(os.environ), timeout=1)
    assert code is None and "started" in out
    time.sleep(3.5)
    assert not marker.exists()


def test_run_shell_still_reports_exit_codes(tmp_path):
    tools = default_registry(Workspace(tmp_path), LocalShell())
    out = tools.run("run_shell", {"command": "echo hi; exit 3"})
    assert "exit_code=3" in out.content and "hi" in out.content


def test_cancel_from_another_thread_stops_a_long_command(tmp_path):
    import threading

    client = FakeClient(resp("tool_use", tool_use("t1", "run_shell", {"command": "sleep 30", "timeout_s": 60})),
                        resp("end_turn", text("never")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path), LocalShell()))
    threading.Timer(0.5, agent.cancel).start()
    start = time.time()
    r = agent.run("wait")
    assert r.stop_reason == "interrupted" and time.time() - start < 10
    assert agent.transcript[-1].results[0].tool_call_id == "t1"
    # the flag does not leak into the next task
    client.responses.insert(0, resp("end_turn", text("ok")))
    assert agent.run("again").stop_reason == "end_turn"
