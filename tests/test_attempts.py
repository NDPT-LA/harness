from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.attempts import best_of, sync_back
from harness.evals import EvalTask, run_trial
from harness.tools.builtin import Workspace, default_registry

BROKEN = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TEST = "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
CHECK = "python -m pytest -q -p no:cacheprovider"


def write_then_stop(content):
    return [resp("tool_use", tool_use("t1", "write_file", {"path": "calc.py", "content": content})),
            resp("end_turn", text(f"wrote {content.split()[-1]}"))]


def factory(scripts):
    made = []

    def make(ws, i):
        client = FakeClient(*scripts[i - 1])
        made.append(ws)
        return Agent(claude(client), default_registry(Workspace(ws)))

    return make, made


def test_keeps_first_passing_attempt_and_stops(tmp_path):
    (tmp_path / "test_calc.py").write_text(TEST)
    (tmp_path / "calc.py").write_text(BROKEN)
    make, made = factory([write_then_stop(BROKEN), write_then_stop(FIXED), write_then_stop(FIXED)])
    res = best_of(3, make, "fix add", tmp_path, check=CHECK)
    assert res.passed and res.chosen.index == 2 and len(res.attempts) == 2  # third never ran
    assert (tmp_path / "calc.py").read_text() == FIXED
    assert all(tmp_path not in ws.parents for ws in made)  # attempts ran in copies


def test_no_pass_keeps_fewest_failures(tmp_path):
    (tmp_path / "test_calc.py").write_text(TEST + "\ndef test_add2():\n    assert add(1, 1) == 2\n")
    half = "def add(a, b):\n    return 2 if (a, b) == (1, 1) else 0\n"
    make, _ = factory([write_then_stop(BROKEN), write_then_stop(half)])
    res = best_of(2, make, "fix add", tmp_path, check=CHECK)
    assert not res.passed and res.chosen.index == 2 and res.chosen.failures == 1
    assert (tmp_path / "calc.py").read_text() == half


def test_keep_failed_false_leaves_workspace(tmp_path):
    (tmp_path / "test_calc.py").write_text(TEST)
    (tmp_path / "calc.py").write_text(BROKEN)
    make, _ = factory([write_then_stop("def add(a, b):\n    return 0\n")])
    res = best_of(1, make, "fix", tmp_path, check=CHECK, keep_failed=False)
    assert res.chosen is None and (tmp_path / "calc.py").read_text() == BROKEN


def test_sync_back_adds_updates_deletes_but_skips_ignored(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for d in (src, dst):
        (d / ".git").mkdir(parents=True)
    (src / "a.py").write_text("new")
    (src / "sub").mkdir()
    (src / "sub" / "b.py").write_text("b")
    (dst / "a.py").write_text("old")
    (dst / "gone.py").write_text("x")
    (dst / ".git" / "HEAD").write_text("keep")
    changed = sync_back(src, dst)
    assert sorted(changed) == ["a.py", "gone.py", "sub/b.py"]
    assert (dst / "a.py").read_text() == "new" and not (dst / "gone.py").exists()
    assert (dst / ".git" / "HEAD").read_text() == "keep"


def test_eval_trial_with_attempts(tmp_path):
    task_dir = tmp_path / "task"
    (task_dir / "workspace").mkdir(parents=True)
    (task_dir / "workspace" / "test_calc.py").write_text(TEST)
    (task_dir / "workspace" / "calc.py").write_text(BROKEN)
    task = EvalTask("t", task_dir, "fix add", check="{python} -m pytest -q -p no:cacheprovider")
    scripts = iter([write_then_stop(BROKEN), write_then_stop(FIXED)])

    def make_agent(ws, _task, _trace):
        return Agent(claude(FakeClient(*next(scripts))), default_registry(Workspace(ws)))

    r = run_trial(task, 1, make_agent, tmp_path / "out", attempts=3, attempt_check=CHECK)
    assert r.passed and r.attempts == 2 and r.tool_calls == 2 and r.turns == 4
