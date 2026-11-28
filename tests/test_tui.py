import threading
import time

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.tools.builtin import LocalShell, Workspace, default_registry
from harness.tui import ApprovalBroker, LineBuffer, Worker, approval_preview


def test_preview_shows_a_diff_for_edits(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    kind, body = approval_preview("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 3"}, tmp_path)
    assert kind == "diff" and "-x = 1" in body and "+x = 3" in body and "--- a/a.py" in body
    kind, body = approval_preview("write_file", {"path": "new.txt", "content": "hi\n"}, tmp_path)
    assert kind == "diff" and "+hi" in body
    assert approval_preview("run_shell", {"command": "pytest -q"}, tmp_path) == ("shell", "pytest -q")


def test_line_buffer_emits_whole_lines():
    out = []
    b = LineBuffer(out.append)
    b.write("Hel")
    b.write("lo\nwor")
    assert out == ["Hello"]
    b.flush()
    assert out == ["Hello", "wor"]


def test_broker_routes_answers_from_another_thread():
    broker, got = ApprovalBroker(), []
    t = threading.Thread(target=lambda: got.append(broker.ask("run_shell", {"command": "ls"})))
    t.start()
    while broker.pending is None:
        time.sleep(0.01)
    assert broker.answer("a") and (t.join() or got == [True])
    assert broker.ask("run_shell", {"command": "ls"}) is True  # always: no question
    assert not broker.answer("y")  # nothing pending
    # after untrusted content, even an "always" tool asks again
    t2 = threading.Thread(target=lambda: got.append(broker.ask("run_shell", {}, tainted="read_file(x)")))
    t2.start()
    while broker.pending is None:
        time.sleep(0.01)
    broker.answer("n")
    t2.join()
    assert got[-1] is False


def test_worker_queues_tasks_and_interrupts(tmp_path):
    client = FakeClient(resp("end_turn", text("one")),
                        resp("tool_use", tool_use("t1", "run_shell", {"command": "sleep 30", "timeout_s": 60})),
                        resp("end_turn", text("three")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path), LocalShell()))
    done = []
    w = Worker(agent, lambda task, out: done.append((task, out.stop_reason)))
    w.submit("first")
    w.submit("second")
    w.submit("third")
    while w.running != "second":
        time.sleep(0.02)
    time.sleep(0.5)  # the sleep command is running by now
    assert w.interrupt()
    while len(done) < 3:
        time.sleep(0.05)
    w.stop()
    assert done == [("first", "end_turn"), ("second", "interrupted"), ("third", "end_turn")]


def test_whole_app_runs_a_task_and_quits(tmp_path, monkeypatch):
    import pytest

    pt = pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.application import create_app_session
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from harness.tui import run_tui

    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.txt").write_text("hello")
    client = FakeClient(resp("tool_use", tool_use("t1", "read_file", {"path": "a.txt"})),
                        resp("end_turn", text("It says hello.")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path)))
    broker, commands = ApprovalBroker(), []
    with create_pipe_input() as inp, create_app_session(input=inp, output=DummyOutput()):
        def type_later():
            time.sleep(0.5)
            inp.send_text("/level\r")
            time.sleep(0.3)
            inp.send_text("what does a.txt say?\r")
            for _ in range(100):
                if len(client.requests) == 2:
                    break
                time.sleep(0.05)
            time.sleep(0.3)
            inp.send_text("\x04")  # Ctrl-D

        threading.Thread(target=type_later, daemon=True).start()
        run_tui(agent, broker, tmp_path, lambda t: commands.append(t) or t == "/level")
    assert commands == ["/level"]
    assert agent.transcript[-1].text == "It says hello."
    assert pt is not None
