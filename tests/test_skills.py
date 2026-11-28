from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.skills import discover_skills, skill_tool, skills_index
from harness.tools.base import ToolRegistry


def make_skill(root, name, description, body, files=None):
    d = root / ".harness" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}")
    for rel, content in (files or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(content)
    return d


def test_progressive_disclosure(tmp_path):
    make_skill(tmp_path, "release-notes", "Write release notes from git history.",
               "1. Run git log.\n2. Group by type.", {"template.md": "## Features\n## Fixes"})
    skills = discover_skills(tmp_path)
    reg = ToolRegistry()
    reg.register(skill_tool(skills))
    client = FakeClient(
        resp("tool_use", tool_use("t1", "skill", {"name": "release-notes"})),
        resp("tool_use", tool_use("t2", "skill", {"name": "release-notes", "file": "template.md"})),
        resp("end_turn", text("ok")))
    Agent(claude(client), reg, instructions=[skills_index(skills)]).run("write release notes")
    system = client.requests[0]["system"]
    assert "release-notes: Write release notes" in system and "Group by type" not in system  # index only
    loaded = client.requests[1]["messages"][-1]["content"][0]["content"]
    assert "Group by type" in loaded and "template.md" in loaded
    assert client.requests[2]["messages"][-1]["content"][0]["content"] == "## Features\n## Fixes"


def test_skill_files_are_confined(tmp_path):
    make_skill(tmp_path, "s", "d", "body")
    reg = ToolRegistry()
    reg.register(skill_tool(discover_skills(tmp_path)))
    assert reg.run("skill", {"name": "s", "file": "../../../etc/passwd"}).is_error
    assert reg.run("skill", {"name": "nope"}).is_error


def test_invalid_skill_is_reported_not_fatal(tmp_path):
    d = tmp_path / ".claude" / "skills" / "bad"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: bad\n---\nno description")
    errors = []
    assert discover_skills(tmp_path, on_error=errors.append) == {} and "description" in errors[0]
