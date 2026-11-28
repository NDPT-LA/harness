from pathlib import Path

from fakes import FakeClient, claude, resp, text

from harness.evals import TrialResult
from harness.optimize import failure_report, optimize, parse_candidates
from harness.sensitivity import Level


def trial(task, passed, level="public"):
    return TrialResult(task, 1, passed, [] if passed else ["check failed (exit 1)"], "end_turn", 3, 2, 0,
                       100, 50, 0.0, 1.0, level, ["local"], "answer", "1 failed")


def test_parse_candidates():
    long = "You are a careful agent. Always run the tests before you finish the task."
    assert parse_candidates(f'Here: ["{long}", "short"]', 3) == [long]
    assert parse_candidates("no json", 2) == []


def test_withholds_failures_above_the_proposers_clearance(tmp_path):
    report, withheld = failure_report([trial("a", False), trial("b", False, "restricted"), trial("c", True)],
                                      tmp_path, {"a": "fix a", "b": "fix b"}, Level.INTERNAL)
    assert "fix a" in report and "fix b" not in report and withheld == 1


def test_keeps_only_a_candidate_that_beats_the_incumbent(tmp_path):
    good = "You are a careful agent. Run the tests before you finish, and fix what fails."
    bad = "You are an agent. Finish as fast as you can, never check anything at all."
    proposer = claude(FakeClient(resp("end_turn", text(f'["{bad}", "{good}"]')),
                                 resp("end_turn", text("[]"))))
    scores = {"base": 1, bad: 0, good: 2}
    calls = []

    def evaluate(system, label):
        calls.append(label)
        n = scores["base" if system.startswith("BASE") else system]
        return [trial(f"t{i}", i < n) for i in range(3)], tmp_path

    out = optimize("BASE prompt", evaluate, proposer, {}, rounds=2, k=2, on_event=lambda m: None, out_dir=tmp_path)
    assert out.best == good and str(out.best_score) == "2/3" and str(out.baseline_score) == "1/3"
    assert calls == ["baseline", "round 1 candidate 1", "round 1 candidate 2"]  # round 2: no usable prompt
    assert (tmp_path / "best.txt").read_text() == good
