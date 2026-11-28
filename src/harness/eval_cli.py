"""`harness-eval`: run the eval suite against a provider, and compare runs.

    uv run harness-eval list
    uv run harness-eval run --provider local --trials 3
    uv run harness-eval run --task fix-off-by-one --model qwen3:8b
    uv run harness-eval compare evals/results/<run-a> evals/results/<run-b>

Runs are non-interactive: the permission policy runs in yolo mode (deny rules
still apply) and shell commands run in the Seatbelt sandbox when available.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from pathlib import Path

from harness.agent import DEFAULT_SYSTEM, Agent, AgentConfig
from harness.config import load_config
from harness.diagnostics import Diagnostics
from harness.dotenv import load_dotenv
from harness.evals import EvalTask, compare, load_tasks, run_suite, summarize
from harness.hooks import HookManager
from harness.instructions import load_instructions
from harness.lessons import LessonBook
from harness.lessons import attach as attach_lessons
from harness.permissions import PermissionPolicy
from harness.repomap import as_instruction as repomap_instruction
from harness.repomap import repo_map_tool
from harness.review import ReviewGate
from harness.secretguard import install as install_secret_guard
from harness.semantic import from_config as semantic_tool
from harness.subagents import delegate_tool
from harness.tools.base import ToolRegistry
from harness.tools.builtin import Workspace, default_registry, make_shell, resolve_sandbox
from harness.tools.todo import TodoList, todo_tool
from harness.tools.todo import install as install_todo
from harness.trace import Trace
from harness.verify import check_gate


def _keep_awake() -> None:
    """On macOS, stop idle sleep while this process runs (a sleeping laptop
    stalls a long local-model run for hours)."""
    import os
    import shutil
    import subprocess

    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _no_human(*_a, **_k) -> str:
    # yolo turns every ordinary ASK into ALLOW, so only what yolo never allows
    # reaches this: actions after untrusted content (taint rules).
    return "Not approved: no human is available in an eval run to approve this action."


def _replay(args) -> None:
    import json as _json

    from harness.instructions import render_instructions
    from harness.replay import assistant_turns, describe, pick_provider, point
    from harness.sessions import SessionStore
    from harness.transcript import AssistantMessage

    store = SessionStore(args.sessions)
    sid = args.session
    if sid == "last":
        listed = store.list()
        if not listed:
            raise SystemExit("no saved sessions")
        sid = listed[0].id
    data = store.load(sid)
    turns = assistant_turns(data.transcript)
    if not args.turn:
        print(f"session {sid}: {len(turns)} assistant turn(s), level {data.level}")
        for n, i in enumerate(turns, 1):
            m = data.transcript[i]
            assert isinstance(m, AssistantMessage)
            print(f"  {n:>3}  {describe(m.text, m.tool_calls).splitlines()[0][:110]}")
        return
    load_dotenv(args.env_file)
    cfg = load_config(args.config, {args.provider: {"model": args.model}} if args.provider and args.model else None)
    p = point(data, args.turn)
    try:
        provider = pick_provider(cfg.router, data, args.provider)
    except PermissionError as exc:
        raise SystemExit(str(exc))
    ws = Path(data.meta.get("workspace") or ".")
    if args.system:
        system = Path(args.system).read_text()
    else:
        system = DEFAULT_SYSTEM + render_instructions(load_instructions(ws) if ws.is_dir() else [])
    tools = list(default_registry(Workspace(ws if ws.is_dir() else Path.cwd())).tools.values())
    if args.dry:
        print(_json.dumps(provider.request(system, tools, p.prefix), ensure_ascii=False, indent=1, default=str))
        return
    print(f"replaying turn {args.turn} of {sid} ({len(p.prefix)} messages before it) on "
          f"{provider.id}:{provider.model}\n")
    print("--- original " + "-" * 50)
    print(describe(p.original.text, p.original.tool_calls))
    turn = provider.complete(system, tools, p.prefix, None)
    print("--- replay " + "-" * 52)
    print(describe(turn.text, turn.tool_calls))
    print(f"\n[{turn.stop} | in={turn.usage.input_tokens} out={turn.usage.output_tokens}]")


def _optimize(args, cfg, tasks, make_agent_for, system, out_dir, meta, report, shell) -> None:
    from harness.optimize import optimize

    proposer = cfg.router.get(args.proposer)
    holdout = load_tasks(args.tasks, holdout=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(tasks_, system_, label):
        d = out_dir / re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-")
        print(f"\n== {label}")
        res = run_suite(tasks_, make_agent_for(system_), d, args.trials, {**meta, "label": label}, report,
                        attempts=args.attempts, attempt_check=args.verify, shell=shell)
        return res, d / "traces"

    outcome = optimize(system, lambda s, label: run(tasks, s, label), proposer, {t.name: t.prompt for t in tasks},
                       rounds=args.rounds, k=args.candidates,
                       evaluate_holdout=(lambda s, label: run(holdout, s, label)[0]) if holdout else None,
                       out_dir=out_dir)
    print(f"\ntuning: baseline {outcome.baseline_score} -> best {outcome.best_score}")
    if outcome.holdout:
        print(f"held-out: baseline {outcome.holdout[0]} -> best {outcome.holdout[1]}")
    print(f"best prompt: {out_dir / 'best.txt'}  (use it with --system, or not: judge by the held-out score)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and compare harness evals.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ls = sub.add_parser("list", help="List tasks.")
    ls.add_argument("--tasks", default="evals/tasks")

    run = argparse.ArgumentParser(add_help=False)  # options shared by run and optimize
    run.add_argument("--tasks", default="evals/tasks", help="Directory of task folders.")
    run.add_argument("--task", action="append", help="Only this task (repeatable).")
    run.add_argument("--tag", action="append", help="Only tasks with this tag (repeatable).")
    run.add_argument("--holdout", action="store_true", help="Run the held-out tasks (never used for tuning).")
    run.add_argument("--all", action="store_true", help="Run tuning and held-out tasks.")
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--config", default="harness.toml")
    run.add_argument("--env-file", default=".env")
    run.add_argument("--provider", help="Default provider id from the config.")
    run.add_argument("--model", help="Override that provider's model.")
    run.add_argument("--sandbox", choices=["auto", "none", "seatbelt", "bubblewrap"], default="auto")
    run.add_argument("--subagents", action="store_true", help="Give the agent the delegate tool.")
    run.add_argument("--label", default="", help="Free text saved with the run (e.g. what you changed).")
    run.add_argument("--system", help="System prompt file to use instead of the built-in one (A/B tests).")
    run.add_argument("--verify", metavar="CMD",
                     help='Test gate: run CMD before the agent may finish (e.g. "python -m pytest -q").')
    run.add_argument("--todo", action="store_true", help="Give the agent the todo_write plan tool and its gate.")
    run.add_argument("--review", action="store_true",
                     help="A reviewer agent checks the diff before the agent may finish.")
    run.add_argument("--repo-map", action="store_true",
                     help="Put a repo map in the system prompt and add the repo_map tool.")
    run.add_argument("--offload", type=int, metavar="CHARS",
                     help="Keep head+tail of tool results over CHARS; the rest via read_output.")
    run.add_argument("--semantic", metavar="MODEL", nargs="?", const="bge-m3",
                     help="Add semantic_search (local Ollama embeddings, default bge-m3).")
    run.add_argument("--lessons", metavar="FILE",
                     help="Learn from runs that got stuck or ended with failing gates, and reuse the lessons.")
    run.add_argument("--no-secret-guard", action="store_true", help="Turn off the secret write guard (on by default).")
    run.add_argument("--diagnostics", action="store_true",
                     help="Report syntax errors (and [lsp.*] servers from the config) after every edit.")
    run.add_argument("--attempts", type=int, default=1,
                     help="Best-of-N: up to N attempts per trial, keeping the first that passes --verify.")
    run.add_argument("--cooldown", type=float, default=0, metavar="S",
                     help="Seconds to pause between trials (keeps a laptop cooler on long local runs).")
    run.add_argument("--max-minutes", type=float, metavar="M",
                     help="Start no new trial after M minutes; the run can be resumed.")
    run.add_argument("--resume", metavar="RUN_DIR", help="Continue an interrupted run (same options).")
    run.add_argument("--out", default="evals/results")
    sub.add_parser("run", parents=[run], help="Run tasks against a provider.")
    opt = sub.add_parser("optimize", parents=[run],
                         help="Improve the system prompt: a proposer model revises it from failures, evals decide.")
    opt.add_argument("--proposer", required=True, help="Provider id that writes candidate prompts.")
    opt.add_argument("--rounds", type=int, default=2)
    opt.add_argument("--candidates", type=int, default=2, help="Candidate prompts per round.")

    cmp = sub.add_parser("compare", help="Compare two runs.")
    cmp.add_argument("a")
    cmp.add_argument("b")

    show = sub.add_parser("show", help="Print a run's summary.")
    show.add_argument("run")

    rp = sub.add_parser("replay", help="Re-ask one turn of a saved session (nothing is executed).")
    rp.add_argument("session", help="Session id, or 'last'.")
    rp.add_argument("--turn", type=int, help="Assistant turn to replay (1-based; default: list the turns).")
    rp.add_argument("--provider", help="Provider id (must be cleared for the session's level).")
    rp.add_argument("--model", help="Override that provider's model.")
    rp.add_argument("--system", help="System prompt file (default: the built-in one + the workspace's AGENTS.md).")
    rp.add_argument("--dry", action="store_true", help="Print the request that would be sent; call nothing.")
    rp.add_argument("--config", default="harness.toml")
    rp.add_argument("--env-file", default=".env")
    rp.add_argument("--sessions", default=".harness/sessions")

    args = parser.parse_args()
    if args.cmd == "list":
        for t in load_tasks(args.tasks, holdout=None):
            print(f"{t.name:28} {'(holdout) ' if t.holdout else ''}[{', '.join(t.tags)}]  {t.prompt[:70]}")
        return
    if args.cmd == "compare":
        print(compare(args.a, args.b))
        return
    if args.cmd == "show":
        print((Path(args.run) / "summary.md").read_text())
        return
    if args.cmd == "replay":
        _replay(args)
        return

    load_dotenv(args.env_file)
    cfg = load_config(args.config)
    target = args.provider or cfg.router.default_provider.id
    if args.model:
        cfg = load_config(args.config, {target: {"model": args.model}})
    if args.provider:
        cfg.router.get(args.provider)
        cfg.router.default = args.provider
    provider = cfg.router.default_provider
    if args.cmd == "optimize":
        tasks = load_tasks(args.tasks, args.task, args.tag, holdout=False)
    else:
        tasks = load_tasks(args.tasks, args.task, args.tag, holdout=None if args.all else args.holdout)
    if not tasks:
        raise SystemExit("no tasks selected")

    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{provider.id}-{provider.model}")
    out_dir = Path(args.resume) if args.resume else Path(args.out) / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    system = Path(args.system).read_text() if args.system else DEFAULT_SYSTEM
    meta = {"provider": provider.id, "model": provider.model, "sandbox": args.sandbox,
            "subagents": args.subagents, "label": args.label, "verify": args.verify, "attempts": args.attempts,
            "todo": args.todo, "review": args.review, "repo_map": args.repo_map, "offload": args.offload,
            "semantic": args.semantic, "lessons": args.lessons, "secret_guard": not args.no_secret_guard,
            "diagnostics": args.diagnostics,
            "system": args.system or "built-in",
            "system_sha": hashlib.sha256(system.encode()).hexdigest()[:10]}
    args.sandbox = resolve_sandbox(args.sandbox)
    shell = make_shell(args.sandbox)
    policy = PermissionPolicy.from_config(cfg.raw.get("permissions", {}))
    policy.set_mode("yolo")  # nobody is there to approve; deny rules still hold

    def make_agent_for(system: str):
        def make_agent(ws: Path, task: EvalTask, trace_path: Path) -> Agent:
            tools = default_registry(Workspace(ws, max_output=500_000) if args.offload else Workspace(ws), shell)
            config = AgentConfig(system=system, floor=cfg.floor, offload_chars=args.offload)
            if args.subagents:
                def read_only() -> ToolRegistry:
                    full, reg = default_registry(Workspace(ws)), ToolRegistry()
                    for n in ("list_dir", "read_file", "grep", "glob"):
                        reg.register(full.tools[n])
                    return reg
                tools.register(delegate_tool(cfg.router, read_only, config, detector=cfg.detector))
            trace = Trace(trace_path)
            hooks = HookManager(cwd=ws)
            if not args.no_secret_guard:
                install_secret_guard(hooks, cfg.detector)
            if args.diagnostics:
                Diagnostics(ws, cfg.raw.get("lsp", {})).install(hooks)
            if args.verify:
                hooks.register("Stop", check_gate(args.verify, ws, shell,
                                                  on_run=lambda code, out: trace.log("verify", exit_code=code,
                                                                                     output=out[-2000:])),
                               name="verify")
            if args.todo:
                todo = TodoList()
                tools.register(todo_tool(todo))
                install_todo(hooks, todo)
            review = None
            if args.review:
                review = ReviewGate(cfg.router, ws, cfg.detector, str(trace_path.with_suffix("")) + "-review.jsonl",
                                    on_verdict=lambda ok, v: trace.log("review", approved=ok, verdict=v[:2000]))
                review.install(hooks)
            if args.semantic:
                sem = semantic_tool({"enabled": True, "model": args.semantic}, Workspace(ws))
                if sem:
                    tools.register(sem)
            extra = []
            if args.repo_map:
                tools.register(repo_map_tool(Workspace(ws)))
                extra = repomap_instruction(Workspace(ws), lambda rel: int(cfg.detector.classify("", rel)[0]))
            agent = Agent(cfg.router, tools, config, approver=policy.approver(_no_human),
                          detector=cfg.detector, trace=trace, hooks=hooks,
                          instructions=load_instructions(ws, global_dir=None) + extra)
            if review:
                review.lead = agent
            if args.lessons:
                attach_lessons(agent, LessonBook(args.lessons))
            return agent
        return make_agent

    _keep_awake()
    print(f"{len(tasks)} task(s) x {args.trials} trial(s) on {provider.id}:{provider.model} -> {out_dir}")

    def report(r) -> None:
        mark = "PASS" if r.passed else "FAIL"
        why = "" if r.passed else "  " + "; ".join(r.reasons)[:100]
        print(f"  {mark}  {r.task:28} #{r.trial}  attempts={r.attempts} turns={r.turns:<3} "
              f"tools={r.tool_calls:<3} {r.seconds:>5.0f}s{why}")

    if args.attempts > 1 and not args.verify:
        raise SystemExit("--attempts needs --verify (the check that picks the attempt to keep)")
    if args.cmd == "optimize":
        _optimize(args, cfg, tasks, make_agent_for, system, out_dir, meta, report, shell)
        return
    results = run_suite(tasks, make_agent_for(system), out_dir, args.trials, meta, report,
                        attempts=args.attempts, attempt_check=args.verify, shell=shell,
                        cooldown_s=args.cooldown, max_minutes=args.max_minutes, on_note=print)
    print()
    print(summarize(results, meta))
    print(f"details: {out_dir}/results.jsonl   traces: {out_dir}/traces/")


if __name__ == "__main__":
    main()
