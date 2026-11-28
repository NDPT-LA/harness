from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.hooks import HookManager
from harness.review import ReviewGate
from harness.sensitivity import Level
from harness.tools.builtin import Workspace, default_registry


def run(tmp_path, lead_script, reviewer_script):
    reviewer_client = FakeClient(*reviewer_script)
    gate = ReviewGate(claude(reviewer_client), tmp_path)
    hooks = HookManager()
    gate.install(hooks)
    client = FakeClient(*lead_script)
    lead = Agent(claude(client), default_registry(Workspace(tmp_path)), hooks=hooks)
    gate.lead = lead
    return lead.run("make slugify collapse dashes"), client, reviewer_client, lead


def edit(new):
    return resp("tool_use", tool_use("t1", "edit_file", {"path": "s.py", "old_string": "OLD", "new_string": new}))


def test_revise_sends_the_author_back_with_the_problems(tmp_path):
    (tmp_path / "s.py").write_text("x = OLD\n")
    result, lead_client, rev_client, _ = run(
        tmp_path,
        [edit("V1"), resp("end_turn", text("done")),
         resp("tool_use", tool_use("t2", "edit_file", {"path": "s.py", "old_string": "V1", "new_string": "V2"})),
         resp("end_turn", text("fixed"))],
        [resp("end_turn", text("REVISE\n- 'a--b' gives 'a--b', should be 'a-b'"))],
    )
    assert result.final_text == "fixed"
    review_task = rev_client.requests[0]["messages"][0]["content"]
    review_task = review_task if isinstance(review_task, str) else review_task[0]["text"]
    assert "make slugify collapse dashes" in review_task and "-x = OLD" in review_task and "+x = V1" in review_task
    assert "a-b" in str(lead_client.requests[2]["messages"][-1]["content"])
    assert len(rev_client.requests) == 1  # reviewed once per task


def test_approve_lets_it_finish(tmp_path):
    (tmp_path / "s.py").write_text("x = OLD\n")
    result, lead_client, _, _ = run(tmp_path, [edit("NEW"), resp("end_turn", text("done"))],
                                    [resp("end_turn", text("APPROVE\nlooks right"))])
    assert result.final_text == "done" and len(lead_client.requests) == 2


def test_no_changes_no_review(tmp_path):
    result, _, rev_client, _ = run(tmp_path, [resp("end_turn", text("just an answer"))], [])
    assert result.final_text == "just an answer" and rev_client.requests == []


def test_lead_level_rises_to_reviewers(tmp_path):
    (tmp_path / "s.py").write_text("x = OLD\n")
    (tmp_path / "secret.txt").write_text("api_key = sk-ant-api03-" + "a" * 40)
    _, _, _, lead = run(
        tmp_path, [edit("NEW"), resp("end_turn", text("done"))],
        [resp("tool_use", tool_use("r1", "read_file", {"path": "secret.txt"})),
         resp("end_turn", text("APPROVE"))])
    assert lead.level == Level.RESTRICTED
