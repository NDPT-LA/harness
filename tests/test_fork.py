from fakes import FakeClient, claude, resp, text

from harness.agent import Agent
from harness.cli import handle_command
from harness.permissions import PermissionPolicy
from harness.sessions import SessionStore
from harness.tools.builtin import Workspace, default_registry


def test_fork_continues_from_before_a_turn_and_keeps_the_old_branch(tmp_path, capsys):
    store = SessionStore(tmp_path / "sessions")
    session = store.create(workspace=str(tmp_path))
    client = FakeClient(resp("end_turn", text("Use Postgres.")), resp("end_turn", text("Use SQLite then.")),
                        resp("end_turn", text("For a small app: SQLite.")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path)), session=session)
    agent.run("Which database?")
    agent.run("Too heavy. Something lighter?")
    handle_command("/history", agent, PermissionPolicy(), None)
    assert "1  Which database?" in capsys.readouterr().out
    assert handle_command("/fork 2", agent, PermissionPolicy(), None)
    out = capsys.readouterr().out
    assert "new session" in out and session.id in out
    agent.run("It is a small app; which one?")
    sent = str(client.requests[-1]["messages"])
    assert "Too heavy" not in sent and "Use Postgres." in sent and "It is a small app" in sent
    old, new = store.load(session.id), store.load(agent.session.id)
    assert [m.text for m in old.transcript][-1] == "Use SQLite then."  # old branch untouched
    assert new.meta["forked_from"] == session.id and new.meta["workspace"] == str(tmp_path)
    assert new.transcript[-1].text == "For a small app: SQLite."


def test_fork_validates_the_turn(tmp_path, capsys):
    agent = Agent(claude(FakeClient()), default_registry(Workspace(tmp_path)))
    assert handle_command("/fork 3", agent, PermissionPolicy(), None)
    assert "usage: /fork N" in capsys.readouterr().out
