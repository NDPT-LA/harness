import pytest

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.replay import assistant_turns, pick_provider, point
from harness.router import Router
from harness.sensitivity import Level
from harness.sessions import SessionStore
from harness.tools.builtin import Workspace, default_registry


def recorded_session(tmp_path):
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.txt").write_text("hello")
    store = SessionStore(tmp_path / "sessions")
    session = store.create(workspace=str(tmp_path / "ws"))
    client = FakeClient(resp("tool_use", tool_use("t1", "read_file", {"path": "a.txt"})),
                        resp("end_turn", text("It says hello.")))
    Agent(claude(client), default_registry(Workspace(tmp_path / "ws")), session=session).run("read a.txt")
    return store.load(session.id)


def test_replay_prefix_ends_before_the_turn(tmp_path):
    data = recorded_session(tmp_path)
    assert len(assistant_turns(data.transcript)) == 2
    p = point(data, 2)
    assert p.original.text == "It says hello."
    assert type(p.prefix[-1]).__name__ == "ToolResultsMessage"
    new = FakeClient(resp("end_turn", text("Hello, it says.")))
    turn = claude(new).complete("sys", [], p.prefix, None)
    assert turn.text == "Hello, it says." and len(new.requests[0]["messages"]) == 3
    with pytest.raises(ValueError):
        point(data, 3)


def test_replay_respects_the_session_level(tmp_path):
    data = recorded_session(tmp_path)
    data.level = data.residual = Level.RESTRICTED
    cloud = claude(FakeClient())
    cloud.clearance = Level.INTERNAL
    with pytest.raises(PermissionError):
        pick_provider(Router([cloud]), data, cloud.id)
