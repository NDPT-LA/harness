from fakes import FakeClient, claude, resp, text

from harness.agent import Agent
from harness.evals import EvalTask, load_results, run_suite
from harness.stats import paired_bootstrap, sign_test, wilson
from harness.tools.builtin import Workspace, default_registry


def test_wilson_known_values():
    lo, hi = wilson(8, 9)
    assert 0.55 < lo < 0.58 and 0.97 < hi < 0.99  # 8/9 is not "89% +- a bit"
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] > 0.9999


def test_bootstrap_and_sign_test():
    a = {f"t{i}": 0.0 for i in range(20)}
    b = dict(a)
    for i in range(15):
        b[f"t{i}"] = 1.0
    delta, lo, hi = paired_bootstrap(a, b)
    assert delta == 0.75 and lo > 0.5
    assert sign_test(a, b)[:2] == (15, 0) and sign_test(a, b)[2] < 0.001
    one = dict(a, t0=1.0)  # one task flips: noise
    _, lo, hi = paired_bootstrap(a, one)
    assert lo <= 0 <= hi and sign_test(a, one)[2] == 1.0


def test_resume_skips_finished_trials_and_rounds_are_interleaved(tmp_path):
    tasks = [EvalTask(n, tmp_path, "say ok", answer_regex="ok") for n in ("a", "b")]
    order = []

    def make(ws, task, trace):
        order.append(task.name)
        return Agent(claude(FakeClient(resp("end_turn", text("ok")))), default_registry(Workspace(ws)))

    out = tmp_path / "run"
    run_suite(tasks, make, out, trials=2, max_minutes=0)  # budget spent: starts nothing
    assert order == []
    run_suite(tasks[:1], make, out, trials=1)  # a partial run: a#1
    results = run_suite(tasks, make, out, trials=2)  # resume: a#1 is skipped
    assert order == ["a", "b", "a", "b"]  # round by round: a1 (first run), b1, a2, b2
    assert sorted((r.task, r.trial) for r in load_results(out)) == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    assert len(results) == 4
