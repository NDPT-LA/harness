"""edit_file, grep, glob, AGENTS.md and stuck detection."""

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig
from harness.instructions import load_instructions
from harness.sensitivity import Detector, Level
from harness.tools.base import ToolContext
from harness.tools.builtin import Workspace, default_registry


def reg(tmp_path):
    return default_registry(Workspace(tmp_path))


# -- edit_file --------------------------------------------------------------

def test_edit_replaces_a_unique_string(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
    out = reg(tmp_path).run("edit_file", {"path": "a.py", "old_string": "y = 2", "new_string": "y = 3"})
    assert not out.is_error and "line 2" in out.content
    assert (tmp_path / "a.py").read_text() == "x = 1\ny = 3\n"


def test_edit_rejects_ambiguous_and_missing(tmp_path):
    (tmp_path / "a.py").write_text("v = 0\nv = 0\n")
    r = reg(tmp_path)
    amb = r.run("edit_file", {"path": "a.py", "old_string": "v = 0", "new_string": "v = 1"})
    assert amb.is_error and "2 times" in amb.content
    miss = r.run("edit_file", {"path": "a.py", "old_string": "nope", "new_string": "x"})
    assert miss.is_error and "not found" in miss.content
    assert (tmp_path / "a.py").read_text() == "v = 0\nv = 0\n"
    all_ = r.run("edit_file", {"path": "a.py", "old_string": "v = 0", "new_string": "v = 1", "replace_all": True})
    assert not all_.is_error and (tmp_path / "a.py").read_text() == "v = 1\nv = 1\n"


# -- grep / glob ------------------------------------------------------------

def test_grep_finds_lines_and_skips_noise(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("def foo():\n    return 1\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("def foo(): pass\n")
    (tmp_path / "img.bin").write_bytes(b"\xff\xfe\x00def foo")
    out = reg(tmp_path).run("grep", {"pattern": r"def foo"}, ToolContext())
    assert out.content == "src/m.py:1: def foo():"


def test_grep_carries_path_sensitivity(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "customers.csv").write_text("name,city\nAn,Hue\n")
    det = Detector()
    det.path_rules["data/*"] = Level.CONFIDENTIAL
    ctx = ToolContext(path_level=lambda p: int(det.classify("", p)[0]))
    out = reg(tmp_path).run("grep", {"pattern": "Hue"}, ctx)
    assert out.level == Level.CONFIDENTIAL  # "An,Hue" alone matches no content rule


def test_glob(tmp_path):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "a.py").write_text("")
    (tmp_path / "README.md").write_text("")
    r = reg(tmp_path)
    assert r.run("glob", {"pattern": "src/**/*.py"}).content == "src/pkg/a.py"
    assert r.run("glob", {"pattern": "../*"}).is_error


# -- AGENTS.md ----------------------------------------------------------------

def test_root_agents_md_goes_into_system_prompt(tmp_path):
    (tmp_path / "AGENTS.md").write_text("Run tests with `make test`.")
    files = load_instructions(tmp_path, global_dir=None)
    client = FakeClient(resp("end_turn", text("ok")))
    Agent(claude(client), reg(tmp_path), instructions=files).run("hi")
    assert "make test" in client.requests[0]["system"]


def test_nested_agents_md_arrives_just_in_time_once(tmp_path):
    (tmp_path / "AGENTS.md").write_text("root rules")
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "AGENTS.md").write_text("use pnpm, not npm")
    (tmp_path / "web" / "app.ts").write_text("export {}")
    r = reg(tmp_path)
    first = r.run("read_file", {"path": "web/app.ts"}).content
    again = r.run("read_file", {"path": "web/app.ts"}).content
    assert "use pnpm" in first and "root rules" not in first  # root is already in the system prompt
    assert "use pnpm" not in again


def test_secrets_in_agents_md_raise_the_level(tmp_path):
    (tmp_path / "AGENTS.md").write_text("deploy with API_KEY=abcdef123456789")
    agent = Agent(claude(FakeClient()), reg(tmp_path), instructions=load_instructions(tmp_path, global_dir=None))
    assert agent.level is Level.RESTRICTED


# -- stuck detection ------------------------------------------------------------

def test_repeated_identical_calls_warn_then_stop(tmp_path):
    same = [resp("tool_use", tool_use(f"t{i}", "list_dir", {"path": "."})) for i in range(10)]
    client = FakeClient(*same)
    result = Agent(claude(client), reg(tmp_path), AgentConfig(stuck_threshold=2)).run("loop")
    assert result.stop_reason == "stuck" and result.turns == 4
    third_result = client.requests[2]["messages"][-1]["content"][0]["content"]
    assert "[harness] You have made this exact call 2 times" in third_result


def test_same_call_with_changing_result_is_not_stuck(tmp_path):
    calls = []
    for i in range(4):
        calls.append(resp("tool_use", tool_use(f"w{i}", "write_file", {"path": f"f{i}.txt", "content": "x"})))
        calls.append(resp("tool_use", tool_use(f"l{i}", "list_dir", {"path": "."})))
    calls.append(resp("end_turn", text("done")))
    result = Agent(claude(FakeClient(*calls)), reg(tmp_path), AgentConfig(stuck_threshold=2)).run("work")
    assert result.stop_reason == "end_turn"


def test_grep_glob_accepts_paths_and_names(tmp_path):
    (tmp_path / "app" / "net").mkdir(parents=True)
    (tmp_path / "app" / "net" / "settings.py").write_text("MAX_HTTP_RETRIES = 7\n")
    (tmp_path / "app" / "cli.py").write_text("MAX_RETRIES_UI = 3\n")
    r = reg(tmp_path)
    for g in ["*.py", "settings.py", "app/**/*.py", "app/net/settings.py", "**/*.py", "./app/**/settings.py"]:
        out = r.run("grep", {"pattern": "MAX_HTTP", "glob": g}, ToolContext()).content
        assert out == "app/net/settings.py:1: MAX_HTTP_RETRIES = 7", g
    both = r.run("grep", {"pattern": "MAX_", "glob": "app/**/*.py"}, ToolContext()).content
    assert "app/cli.py" in both  # ** matches zero directories too
    assert r.run("grep", {"pattern": "MAX_", "glob": "src/**/*.py"}, ToolContext()).content == "(no matches)"


def test_ripgrep_and_python_scan_agree(tmp_path, monkeypatch):
    import pytest

    from harness.tools import builtin

    if not builtin._rg_binary():
        pytest.skip("ripgrep not installed")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("def get_usr(x):\n    return x\n")
    (tmp_path / "src" / "b.txt").write_text("get_usr here\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "c.py").write_text("get_usr\n")
    reg = builtin.default_registry(builtin.Workspace(tmp_path))
    fast = reg.run("grep", {"pattern": r"get_usr(?=\()", "glob": "*.py"}).content
    monkeypatch.setattr(builtin, "_rg_binary", lambda: None)
    slow = reg.run("grep", {"pattern": r"get_usr(?=\()", "glob": "*.py"}).content
    assert fast == slow == "src/a.py:1: def get_usr(x):"
    monkeypatch.undo()
    for g in ("src/**/*.py", "**/*.py", "src/*.py", "*.txt"):
        fast = reg.run("grep", {"pattern": "get_usr", "glob": g}).content
        monkeypatch.setattr(builtin, "_rg_binary", lambda: None)
        assert reg.run("grep", {"pattern": "get_usr", "glob": g}).content == fast, g
        monkeypatch.undo()
