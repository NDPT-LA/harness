"""Validate the eval tasks themselves, and the eval machinery."""

from pathlib import Path

import pytest
from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent
from harness.evals import compare, load_tasks, run_suite, validate_task
from harness.tools.builtin import Workspace, default_registry

TASKS = load_tasks(Path(__file__).parent.parent / "evals" / "tasks", holdout=None)


@pytest.mark.parametrize("task", TASKS, ids=[t.name for t in TASKS])
def test_task_discriminates(task):
    assert validate_task(task) == []


def test_runner_and_compare(tmp_path):
    task = next(t for t in TASKS if t.name == "fix-off-by-one")
    fixed = (task.dir / "solution" / "mathx.py").read_text()

    def make(script):
        def factory(ws, _task, trace):
            return Agent(claude(FakeClient(*script())), default_registry(Workspace(ws)))
        return factory

    good = lambda: [resp("tool_use", tool_use("t1", "write_file", {"path": "mathx.py", "content": fixed})),  # noqa: E731
                    resp("end_turn", text("fixed"))]
    bad = lambda: [resp("end_turn", text("looks fine to me"))]  # noqa: E731
    a = run_suite([task], make(bad), tmp_path / "a", trials=2)
    b = run_suite([task], make(good), tmp_path / "b", trials=2)
    assert [r.passed for r in a] == [False, False] and [r.passed for r in b] == [True, True]
    assert b[0].tool_calls == 1 and (tmp_path / "b" / "summary.md").exists()
    report = compare(tmp_path / "a", tmp_path / "b")
    assert "| fix-off-by-one | 0/2 | 2/2 | better |" in report
