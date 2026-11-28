from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.subagents import ChangeStore, apply_changes_tool, delegate_edit_tool
from harness.tools.builtin import Workspace, default_registry


def make(tmp_path, lead_script, sub_script):
    store = ChangeStore()
    sub = claude(FakeClient(*sub_script))
    tools = default_registry(Workspace(tmp_path))
    tools.register(delegate_edit_tool(sub, tmp_path, lambda root: default_registry(Workspace(root)), store))
    tools.register(apply_changes_tool(tmp_path, store))
    lead_client = FakeClient(*lead_script)
    return Agent(claude(lead_client), tools), lead_client, store


SUB = [resp("tool_use", tool_use("s1", "edit_file", {"path": "a.py", "old_string": "1", "new_string": "2"})),
       resp("end_turn", text("changed 1 to 2"))]


def test_changes_stay_in_the_copy_until_applied(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    lead, client, _store = make(tmp_path, [
        resp("tool_use", tool_use("t1", "delegate_edit", {"task": "set x to 2"})),
        resp("tool_use", tool_use("t2", "apply_changes", {"id": "changes_1"})),
        resp("end_turn", text("done")),
    ], SUB)
    seen = []
    lead.on_tool = lambda name, inp, result, err: seen.append((name, (tmp_path / "a.py").read_text()))
    lead.run("set x to 2")
    assert seen[0] == ("delegate_edit", "x = 1\n")  # not applied by the sub-agent
    assert seen[1] == ("apply_changes", "x = 2\n")
    report = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert "-x = 1" in report and "+x = 2" in report and "NOT applied" in report
    assert lead._files_changed == ["a.py"]


def test_refuses_when_the_file_moved_on(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    lead, client, _ = make(tmp_path, [
        resp("tool_use", tool_use("t1", "delegate_edit", {"task": "set x to 2"})),
        resp("tool_use", tool_use("t2", "write_file", {"path": "a.py", "content": "x = 9\n"})),
        resp("tool_use", tool_use("t3", "apply_changes", {"id": "changes_1"})),
        resp("end_turn", text("ok")),
    ], SUB)
    lead.run("go")
    result = client.requests[3]["messages"][-1]["content"][0]
    assert result["is_error"] and "changed since" in result["content"]
    assert (tmp_path / "a.py").read_text() == "x = 9\n"
