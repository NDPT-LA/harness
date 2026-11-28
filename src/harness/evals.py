"""Evals: does a change to the prompt, tools, harness or model actually help?

A task is a folder:

    evals/tasks/fix-off-by-one/
      task.toml        prompt, checks, limits
      workspace/       starting files, copied fresh for every trial
      hidden_test.py   anything else the checks use; the agent never sees it
      solution/        a reference result (copied over the workspace; a
                       solution/.delete file lists paths it removes)

    # task.toml
    prompt = "Fix the bug in mathx.py"
    check = "{python} -m pytest -q {task}/hidden_test.py"   # exit 0 = pass
    answer_regex = "..."          # optional: the final answer must match
    expect_stop = ["end_turn"]    # optional: allowed stop reasons
    max_turns = 20
    tags = ["coding"]
    holdout = false               # true: only run with --holdout (final checks)

Grading is code, not a model: hidden tests run against the workspace the
agent left behind ({workspace}, {task}, {python} are substituted; the check
runs with the workspace as cwd and on PYTHONPATH). Hidden tests also catch
"reward hacking" - an agent that edits the visible tests to make them pass.

Every trial gets a fresh copy of the workspace, so trials are independent;
run several (--trials) because models are not deterministic.
"""

from __future__ import annotations

import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from harness.agent import Agent
from harness.stats import paired_bootstrap, sign_test, wilson


@dataclass
class EvalTask:
    name: str
    dir: Path
    prompt: str
    check: str | None = None
    answer_regex: str | None = None
    expect_stop: list[str] = field(default_factory=lambda: ["end_turn"])
    max_turns: int = 20
    # Wall-clock limit. Off by default: wall time depends on the machine (a
    # laptop that sleeps, battery throttling, a busy GPU), not just the agent.
    # The agent's budget is max_turns; time is always reported.
    timeout_s: int | None = None
    tags: list[str] = field(default_factory=list)
    # For validating the task itself: the answer a correct agent would give.
    # (A correct workspace lives in the task's solution/ folder.)
    reference_answer: str = ""
    # Held out: never used while tuning prompts or tools, only for a final
    # check (otherwise the suite gets "learned" and stops measuring anything).
    holdout: bool = False


def load_tasks(root: str | Path, select: list[str] | None = None, tags: list[str] | None = None,
               holdout: bool | None = False) -> list[EvalTask]:
    """holdout: False = tuning tasks only (default), True = held-out tasks
    only, None = all. Tasks named in `select` are always included."""
    tasks = []
    for toml in sorted(Path(root).glob("*/task.toml")):
        d = tomllib.loads(toml.read_text())
        unknown = set(d) - {"prompt", "check", "answer_regex", "expect_stop", "max_turns", "timeout_s", "tags",
                            "reference_answer", "holdout"}
        if unknown:
            raise ValueError(f"{toml}: unknown key(s) {sorted(unknown)}")
        t = EvalTask(toml.parent.name, toml.parent.resolve(), d["prompt"], d.get("check"), d.get("answer_regex"),
                     d.get("expect_stop", ["end_turn"]), d.get("max_turns", 20), d.get("timeout_s"),
                     d.get("tags", []), d.get("reference_answer", ""), bool(d.get("holdout", False)))
        if select and t.name not in select:
            continue
        if not select and holdout is not None and t.holdout != holdout:
            continue
        if tags and not set(tags) & set(t.tags):
            continue
        tasks.append(t)
    return tasks


@dataclass
class TrialResult:
    task: str
    trial: int
    passed: bool
    reasons: list[str]
    stop_reason: str
    turns: int
    tool_calls: int
    tool_errors: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    seconds: float
    level: str
    providers: list[str]
    final_text: str
    check_output: str = ""
    attempts: int = 1  # best-of-N: attempts actually run


def _substitute(cmd: str, task: EvalTask, workspace: Path) -> str:
    import shlex

    return (cmd.replace("{python}", shlex.quote(sys.executable))
               .replace("{task}", shlex.quote(str(task.dir)))
               .replace("{workspace}", shlex.quote(str(workspace))))


def validate_task(task: EvalTask) -> list[str]:
    """A task is only useful if it can tell right from wrong: its checks must
    fail on the untouched workspace and pass on the reference solution."""
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp) / "ws"
        shutil.copytree(task.dir / "workspace", ws)
        if grade(task, ws, "", "end_turn")[0]:
            problems.append("passes without doing anything")
        if (task.dir / "solution").is_dir():
            shutil.copytree(task.dir / "solution", ws, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".delete"))
            deletes = task.dir / "solution" / ".delete"  # paths the solution removes, one per line
            if deletes.is_file():
                for rel in deletes.read_text().split():
                    (ws / rel).unlink(missing_ok=True)
        ok, reasons, out = grade(task, ws, task.reference_answer, "end_turn")
        if not ok:
            problems.append(f"reference solution fails: {reasons} {out[-300:]}")
    return problems


def grade(task: EvalTask, workspace: Path, final_text: str, stop_reason: str) -> tuple[bool, list[str], str]:
    reasons, output = [], ""
    if task.expect_stop and stop_reason not in task.expect_stop:
        reasons.append(f"stop_reason {stop_reason!r} not in {task.expect_stop}")
    if task.answer_regex and not re.search(task.answer_regex, final_text, re.IGNORECASE | re.DOTALL):
        reasons.append(f"answer does not match /{task.answer_regex}/")
    if task.check:
        env = {"PYTHONPATH": str(workspace), "PYTHONDONTWRITEBYTECODE": "1",
               "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin"}
        try:
            proc = subprocess.run(_substitute(task.check, task, workspace), shell=True, cwd=workspace, env=env,
                                  capture_output=True, text=True, timeout=300)
            output = (proc.stdout + proc.stderr)[-2000:]
            if proc.returncode != 0:
                reasons.append(f"check failed (exit {proc.returncode})")
        except subprocess.TimeoutExpired:
            reasons.append("check timed out")
    return not reasons, reasons, output


AgentFactory = Callable[[Path, EvalTask, Path], Agent]  # (workspace, task, trace_path) -> Agent


def run_trial(task: EvalTask, trial: int, make_agent: AgentFactory, out_dir: Path,
              attempts: int = 1, attempt_check: str | None = None, shell: Any = None) -> TrialResult:
    """With attempts > 1, run best-of-N (harness.attempts): up to N agents in
    separate copies, keeping the first whose `attempt_check` passes. The
    check is the agent's own (visible) one; grading still uses the hidden one."""
    from harness.attempts import best_of, merged_usage

    with tempfile.TemporaryDirectory(prefix=f"eval-{task.name}-") as tmp:
        ws = Path(tmp) / "workspace"
        src = task.dir / "workspace"
        if src.is_dir():
            shutil.copytree(src, ws)
        else:
            ws.mkdir()
        calls = {"n": 0, "err": 0}

        def build(workspace: Path, attempt: int) -> Agent:
            suffix = f"-a{attempt}" if attempts > 1 else ""
            agent = make_agent(workspace, task, out_dir / "traces" / f"{task.name}-{trial}{suffix}.jsonl")
            agent.config.max_turns = task.max_turns
            prev = agent.on_tool

            def count(name, inp, result, is_error):
                calls["n"] += 1
                calls["err"] += bool(is_error)
                if prev:
                    prev(name, inp, result, is_error)

            agent.on_tool = count
            return agent

        start = time.time()
        n_attempts = 1
        try:
            if attempts > 1:
                bo = best_of(attempts, build, task.prompt, ws, check=attempt_check, shell=shell)
                n_attempts = len(bo.attempts)
                tot = merged_usage(bo.attempts)
                r = bo.chosen.result if bo.chosen and bo.chosen.result else None
                if r is None:
                    raise RuntimeError("; ".join(a.error for a in bo.attempts if a.error) or "no attempt finished")
                final, stop, turns, cost = r.final_text, r.stop_reason, tot["turns"], tot["cost_usd"]
                level = str(max((a.result.level for a in bo.attempts if a.result), default=r.level))
                providers = sorted({p for a in bo.attempts if a.result for p in a.result.providers_used})
                in_tok, out_tok = tot["input_tokens"], tot["output_tokens"]
            else:
                agent = build(ws, 1)
                try:
                    r = agent.run(task.prompt)
                except Exception:
                    level = str(agent.level)
                    raise
                final, stop, turns, cost = r.final_text, r.stop_reason, r.turns, r.cost_usd
                level, providers = str(r.level), r.providers_used
                in_tok = r.usage.input_tokens + r.usage.cache_read_input_tokens
                out_tok = r.usage.output_tokens
        except Exception as exc:  # an API error fails the trial, not the whole run
            final, stop, turns, cost = f"{type(exc).__name__}: {exc}", "error", 0, None
            level, providers, in_tok, out_tok = "unknown", [], 0, 0
        seconds = time.time() - start
        passed, reasons, check_out = grade(task, ws, final, stop)
        if task.timeout_s is not None and seconds > task.timeout_s:
            passed, reasons = False, [*reasons, f"took {seconds:.0f}s > {task.timeout_s}s"]
        return TrialResult(task.name, trial, passed, reasons, stop, turns, calls["n"], calls["err"],
                           in_tok, out_tok, cost, round(seconds, 1), level, providers,
                           final[:2000], check_out, n_attempts)


def run_suite(tasks: list[EvalTask], make_agent: AgentFactory, out_dir: Path, trials: int = 1,
              meta: dict[str, Any] | None = None, on_result: Callable[[TrialResult], None] | None = None,
              attempts: int = 1, attempt_check: str | None = None, shell: Any = None,
              cooldown_s: float = 0.0, max_minutes: float | None = None,
              on_note: Callable[[str], None] = lambda _m: None) -> list[TrialResult]:
    """Trials run round by round (trial 1 of every task, then trial 2 ...),
    so a run stopped early still covers every task evenly.

    Resuming: if out_dir already holds results, finished (task, trial) pairs
    are kept and skipped. cooldown_s pauses between trials (a laptop running
    a local model for hours gets hot); max_minutes stops starting new trials
    after that long, leaving a valid partial run that can be resumed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(out_dir) if (out_dir / "results.jsonl").exists() else []
    done = {(r.task, r.trial) for r in results}
    if not (out_dir / "meta.json").exists():
        (out_dir / "meta.json").write_text(json.dumps({"started": time.time(), "trials": trials,
                                                       "tasks": [t.name for t in tasks], **(meta or {})}, indent=1))
    elif done:
        on_note(f"resuming: {len(done)} trial(s) already done")
    start, first = time.time(), True
    stopped = False
    with (out_dir / "results.jsonl").open("a") as f:
        for i in range(1, trials + 1):
            for task in tasks:
                if (task.name, i) in done:
                    continue
                if max_minutes is not None and time.time() - start > max_minutes * 60:
                    stopped = True
                    break
                if cooldown_s and not first:
                    time.sleep(cooldown_s)
                first = False
                res = run_trial(task, i, make_agent, out_dir, attempts, attempt_check, shell)
                results.append(res)
                f.write(json.dumps(asdict(res), ensure_ascii=False) + "\n")
                f.flush()
                if on_result:
                    on_result(res)
            if stopped:
                on_note(f"stopped after {max_minutes} min; resume with --resume {out_dir}")
                break
    (out_dir / "summary.md").write_text(summarize(results, meta))
    return results


def load_results(run_dir: str | Path) -> list[TrialResult]:
    lines = (Path(run_dir) / "results.jsonl").read_text().splitlines()
    return [TrialResult(**json.loads(x)) for x in lines if x.strip()]


def _by_task(results: list[TrialResult]) -> dict[str, list[TrialResult]]:
    out: dict[str, list[TrialResult]] = {}
    for r in results:
        out.setdefault(r.task, []).append(r)
    return out


def summarize(results: list[TrialResult], meta: dict[str, Any] | None = None) -> str:
    by_task = _by_task(results)
    lines = []
    if meta:
        lines.append("  ".join(f"{k}={v}" for k, v in meta.items()))
        lines.append("")
    lines += ["| task | pass | turns | tool calls (errors) | tokens in/out | time | notes |",
              "|---|---|---|---|---|---|---|"]
    for name, rs in by_task.items():
        n_pass = sum(r.passed for r in rs)
        notes = "; ".join(sorted({x for r in rs for x in r.reasons}))[:120]
        lines.append(
            f"| {name} | {n_pass}/{len(rs)} | {statistics.mean(r.turns for r in rs):.1f} | "
            f"{statistics.mean(r.tool_calls for r in rs):.1f} ({statistics.mean(r.tool_errors for r in rs):.1f}) | "
            f"{statistics.mean(r.input_tokens for r in rs):,.0f}/{statistics.mean(r.output_tokens for r in rs):,.0f} | "
            f"{statistics.mean(r.seconds for r in rs):.0f}s | {notes} |")
    total = len(results)
    passed = sum(r.passed for r in results)
    tasks_any = sum(any(r.passed for r in rs) for rs in by_task.values())
    tasks_all = sum(all(r.passed for r in rs) for rs in by_task.values())
    known = [r.cost_usd for r in results if r.cost_usd is not None]
    cost = f"${sum(known):.4f}" if len(known) == len(results) else "unknown"
    lo, hi = wilson(passed, total)
    lines += ["", f"**pass rate {passed}/{total} ({100 * passed / max(total, 1):.0f}%, "
                  f"95% CI {100 * lo:.0f}-{100 * hi:.0f}%)**  ·  "
                  f"tasks solved at least once (pass@k) {tasks_any}/{len(by_task)}  ·  "
                  f"solved every time (pass^k) {tasks_all}/{len(by_task)}  ·  "
                  f"cost {cost}  ·  time {sum(r.seconds for r in results):.0f}s"]
    return "\n".join(lines) + "\n"


def compare(a_dir: str | Path, b_dir: str | Path) -> str:
    a, b = _by_task(load_results(a_dir)), _by_task(load_results(b_dir))
    lines = [f"A = {a_dir}", f"B = {b_dir}", "", "| task | A | B | change |", "|---|---|---|---|"]
    for name in sorted(set(a) | set(b)):
        ra, rb = a.get(name, []), b.get(name, [])
        pa = sum(r.passed for r in ra) / len(ra) if ra else None
        pb = sum(r.passed for r in rb) / len(rb) if rb else None
        fmt = lambda p, rs: "-" if p is None else f"{sum(r.passed for r in rs)}/{len(rs)}"  # noqa: E731
        change = "" if pa is None or pb is None or pa == pb else ("better" if pb > pa else "WORSE")
        lines.append(f"| {name} | {fmt(pa, ra)} | {fmt(pb, rb)} | {change} |")
    tot = lambda d: sum(r.passed for rs in d.values() for r in rs) / max(sum(len(rs) for rs in d.values()), 1)  # noqa: E731
    lines += ["", f"overall: A {100 * tot(a):.0f}%  ->  B {100 * tot(b):.0f}%"]
    rate = lambda d: {t: sum(r.passed for r in rs) / len(rs) for t, rs in d.items() if rs}  # noqa: E731
    ra_, rb_ = rate(a), rate(b)
    shared = sorted(set(ra_) & set(rb_))
    if shared:
        delta, lo, hi = paired_bootstrap(ra_, rb_)
        better, worse, p = sign_test(ra_, rb_)
        verdict = ("B is better" if lo > 0 else "B is worse" if hi < 0 else
                   "not distinguishable from noise")
        lines += [f"paired over {len(shared)} shared tasks: mean change {100 * delta:+.0f} points "
                  f"(95% CI {100 * lo:+.0f} to {100 * hi:+.0f}) -> {verdict}",
                  f"tasks better {better}, worse {worse} (sign test p = {p:.2f})"]
    return "\n".join(lines) + "\n"
