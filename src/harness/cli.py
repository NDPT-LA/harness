"""Interactive REPL: `uv run harness --workspace ./sandbox [--config harness.toml]`."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from harness.agent import Agent, AgentConfig
from harness.attempts import best_of
from harness.checkpoints import MUTATING_TOOLS, Checkpointer
from harness.config import load_config
from harness.diagnostics import from_config as diagnostics_from_config
from harness.dotenv import load_dotenv
from harness.hooks import HookManager
from harness.instructions import load_instructions
from harness.lessons import LessonBook
from harness.lessons import attach as attach_lessons
from harness.mcp_client import load_mcp
from harness.mentions import expand as expand_mentions
from harness.netproxy import EgressProxy
from harness.permissions import PermissionPolicy
from harness.repomap import as_instruction as repomap_instruction
from harness.repomap import repo_map_tool
from harness.review import ReviewGate
from harness.secretguard import install as install_secret_guard
from harness.semantic import from_config as semantic_tool
from harness.sensitivity import Level
from harness.sessions import SessionStore
from harness.skills import discover_skills, skill_tool, skills_index
from harness.subagents import ChangeStore, UsageSink, apply_changes_tool, delegate_edit_tool, delegate_tool
from harness.telemetry import setup as telemetry_setup
from harness.tools.background import BackgroundManager, register_background_tools
from harness.tools.base import ToolRegistry
from harness.tools.builtin import Workspace, default_registry, make_shell, resolve_sandbox
from harness.tools.memory import MemoryStore, memory_tool
from harness.tools.todo import TodoList, todo_tool
from harness.tools.todo import install as install_todo
from harness.trace import Trace
from harness.transcript import UserMessage
from harness.verify import from_config as verify_gate

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"
_state = {"kind": "", "speaker": "assistant"}


def _reset_stream() -> None:
    _state["kind"] = ""


def ask_approval(name: str, tool_input: dict[str, Any], risk: str | None = None,
                 tainted: str | None = None) -> bool:
    _reset_stream()
    preview = json.dumps(tool_input, ensure_ascii=False, indent=2)
    if len(preview) > 1500:
        preview = preview[:1500] + "\n..."
    print(f"\n[approval] {name}" + (f"  (model-rated risk: {risk})" if risk else "") + f"\n{preview}")
    if tainted:
        print(f"{BOLD}  note: the agent has read untrusted content (first from {tainted}); make sure this is "
              f"what YOU asked for, not an instruction it found there.{RESET}")
    return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}


def print_delta(kind: str, chunk: str) -> None:
    """Stream tokens to the terminal; reasoning is dimmed."""
    if kind != _state["kind"]:
        print(f"\n{DIM}[thinking]{RESET} " if kind == "thinking" else f"\n{_state['speaker']}> ", end="")
        _state["kind"] = kind
    print(f"{DIM}{chunk}{RESET}" if kind == "thinking" else chunk, end="", flush=True)


def print_tool(name: str, tool_input: dict[str, Any], result: str, is_error: bool) -> None:
    _reset_stream()
    arg = json.dumps(tool_input, ensure_ascii=False)
    arg = arg if len(arg) <= 120 else arg[:117] + "..."
    first = result.splitlines()[0] if result else ""
    print(f"\n{DIM}  -> {name} {arg}  [{'x' if is_error else 'ok'}] {first[:100]}{RESET}", end="")


def print_route(provider, level: Level, reason: str) -> None:
    _reset_stream()
    _state["speaker"] = provider.id
    print(f"\n{BOLD}[route] {provider.id} ({provider.model}) | level={level} | {reason}{RESET}", end="")


def main() -> None:
    parser = argparse.ArgumentParser(description="A provider-neutral agent harness.")
    parser.add_argument("--workspace", help="Directory the agent may touch (default ./sandbox, or the "
                        "resumed session's).")
    parser.add_argument("--resume", metavar="ID", help="Continue a saved session ('last' for the newest).")
    parser.add_argument("--sessions", action="store_true", help="List saved sessions and exit.")
    parser.add_argument("--config", default="harness.toml", help="Providers, routing and sensitivity rules.")
    parser.add_argument("--env-file", default=".env", help="Load API keys from this file.")
    parser.add_argument("--provider", help="Use this provider id from the config as the default.")
    parser.add_argument("--model", help="Override the default provider's model.")
    parser.add_argument("--level", choices=[str(lv) for lv in Level],
                        help="Session sensitivity floor (overrides the config).")
    parser.add_argument("--mode", choices=["default", "auto-edit", "plan", "yolo"],
                        help="Permission mode (default: [permissions] mode in the config, else default).")
    parser.add_argument("--yolo", action="store_true", help="Same as --mode yolo.")
    parser.add_argument("--sandbox", choices=["auto", "none", "seatbelt", "bubblewrap", "docker"],
                        help="Where shell commands run (default: [sandbox] mode in the config, else none).")
    parser.add_argument("--network", action="store_true", help="Allow network access inside the sandbox.")
    parser.add_argument("--docker", action="store_true", help="Same as --sandbox docker.")
    parser.add_argument("--no-subagents", action="store_true", help="Disable the delegate tool.")
    parser.add_argument("--tui", action="store_true",
                        help="Terminal UI: queue messages while it works, Esc interrupts, diffs in approvals "
                             "(needs the 'tui' extra).")
    parser.add_argument("--memory-dir", default=".harness/memory",
                        help="Persistent memory directory ('' to disable).")
    args = parser.parse_args()

    store = SessionStore()
    if args.sessions:
        for info in store.list()[:30]:
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(info.modified))
            print(f"{info.id}  {when}  {info.messages:>4} msgs  {info.title}")
        return
    resumed = store.load(args.resume) if args.resume else None

    load_dotenv(args.env_file)
    try:
        cfg = load_config(args.config)
        target = args.provider or cfg.router.default_provider.id
        if args.model:
            cfg = load_config(args.config, {target: {"model": args.model}})
    except ValueError as exc:
        raise SystemExit(f"config error: {exc}")
    if args.provider:
        cfg.router.get(args.provider)  # KeyError for an unknown id
        cfg.router.default = args.provider
    floor = Level.parse(args.level) if args.level else cfg.floor
    status = telemetry_setup(cfg.raw.get("telemetry", {}))
    if status:
        print(status)

    root = Path(args.workspace or (resumed.meta.get("workspace") if resumed else None) or "./sandbox")
    root.mkdir(parents=True, exist_ok=True)
    trace_path = Path("runs") / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"

    offload = cfg.raw.get("context", {}).get("offload_chars")
    workspace = Workspace(root, max_output=500_000) if offload else Workspace(root)
    sandbox = "docker" if args.docker else (args.sandbox or cfg.sandbox.get("mode", "none"))
    network = args.network or cfg.sandbox.get("network", False)
    sandbox = resolve_sandbox(sandbox)
    allow_hosts = cfg.sandbox.get("allow_hosts") or []
    proxy = None
    if allow_hosts:
        if sandbox != "seatbelt":
            raise SystemExit("[sandbox] allow_hosts needs mode = \"seatbelt\" (it is what forces traffic "
                             "through the proxy)")
        proxy = EgressProxy(list(allow_hosts), on_connect=lambda e: None if e.allowed else print(
            f"\n{BOLD}[network] blocked {e.host}:{e.port} (not in allow_hosts){RESET}")).start()
    try:
        shell = make_shell(sandbox, network, proxy)
    except ValueError as exc:
        raise SystemExit(str(exc))
    tools = default_registry(workspace, shell)
    background = BackgroundManager(workspace, shell)
    register_background_tools(tools, background)
    if args.memory_dir:
        tools.register(memory_tool(MemoryStore(args.memory_dir)))
    skills = discover_skills(root, cfg.raw.get("skills", {}).get("dirs"),
                             on_error=lambda msg: print(f"{BOLD}[skills]{RESET} {msg}"))
    if skills:
        tools.register(skill_tool(skills))
        print(f"skills: {', '.join(sorted(skills))}")
    mcp = load_mcp(cfg.raw.get("mcp", {}), tools, on_error=lambda msg: print(f"{BOLD}[mcp]{RESET} {msg}"))
    if mcp:
        print(f"mcp: {sum(len(s.tools) for s in mcp.servers.values())} tools from "
              f"{', '.join(mcp.servers) or 'no servers'}")

    config = AgentConfig(floor=floor, risk_assessment=bool(cfg.raw.get("permissions", {}).get("risk_assessment")),
                         offload_chars=int(offload) if offload else None)
    sink = UsageSink()
    if not args.no_subagents:
        def read_only_tools() -> ToolRegistry:
            full, reg = default_registry(workspace), ToolRegistry()
            for name in ("list_dir", "read_file", "grep", "glob"):
                reg.register(full.tools[name])
            return reg

        tools.register(delegate_tool(cfg.router, read_only_tools, config, sink,
                                     trace_dir=str(trace_path.with_suffix("")), detector=cfg.detector))

    session = store.writer_for(resumed.id) if resumed else store.create(
        workspace=str(root.resolve()), floor=str(floor),
        providers=[f"{p.id}:{p.model}" for p in cfg.router.providers])

    hooks = HookManager.from_config(cfg.raw.get("hooks", {}), cwd=root.resolve())
    hooks.session_id = session.id
    hooks.on_warning = lambda msg: print(f"\n{DIM}[hook] {msg}{RESET}")
    if cfg.raw.get("secrets", {}).get("guard", True):
        install_secret_guard(hooks, cfg.detector)
    try:
        diagnostics = diagnostics_from_config(cfg.raw, root.resolve(),
                                              on_error=lambda m: print(f"{BOLD}[diagnostics]{RESET} {m}"))
    except ValueError as exc:
        raise SystemExit(f"config error: {exc}")
    if diagnostics:
        diagnostics.install(hooks)
    checkpointer = None
    if cfg.raw.get("checkpoints", {}).get("enabled", True):
        checkpointer = Checkpointer(root)
        hooks.register("PreToolUse", checkpointer.hook, matcher="|".join(MUTATING_TOOLS), name="checkpoint")

    try:
        gate = verify_gate(cfg.raw.get("verify", {}), root.resolve(), shell,
                           on_run=lambda code, _out: print(f"\n{DIM}[verify] checks exited {code}{RESET}"))
    except ValueError as exc:
        raise SystemExit(f"config error: {exc}")
    if gate:
        hooks.register("Stop", gate, name="verify")
    try:
        sem = semantic_tool(cfg.raw.get("semantic_search", {}), workspace)
    except ValueError as exc:
        raise SystemExit(f"config error: {exc}")
    if sem:
        tools.register(sem)
    repo_map_block = []
    if cfg.raw.get("repo_map", {}).get("enabled", False):
        tools.register(repo_map_tool(workspace))
        repo_map_block = repomap_instruction(workspace, lambda rel: int(cfg.detector.classify("", rel)[0]),
                                             int(cfg.raw["repo_map"].get("budget", 6000)))
    review = None
    if cfg.raw.get("review", {}).get("enabled", False):
        review = ReviewGate(cfg.router, root.resolve(), cfg.detector, str(trace_path.with_suffix("")) + "-review.jsonl",
                            max_turns=int(cfg.raw["review"].get("max_turns", 12)),
                            on_verdict=lambda ok, v: print(f"\n{BOLD}[review] {'approved' if ok else 'revise'}{RESET}"
                                                           f"{'' if ok else chr(10) + v[:600]}"))
        review.install(hooks)
    if cfg.raw.get("todo", {}).get("enabled", True):
        todo = TodoList()
        tools.register(todo_tool(todo))
        install_todo(hooks, todo, int(cfg.raw.get("todo", {}).get("remind_every", 6)))

    broker = None
    if args.tui:
        try:
            import prompt_toolkit  # noqa: F401
            import rich  # noqa: F401

            from harness.tui import ApprovalBroker
        except ImportError:
            raise SystemExit("--tui needs the 'tui' extra: uv sync --extra tui") from None
        broker = ApprovalBroker()
    ask = broker.ask if broker else ask_approval
    policy = PermissionPolicy.from_config(cfg.raw.get("permissions", {}))
    if args.mode or args.yolo:
        policy.set_mode("yolo" if args.yolo else args.mode)
    if not args.no_subagents:
        changes = ChangeStore()
        tools.register(delegate_edit_tool(cfg.router, root, lambda r: default_registry(Workspace(r), shell), changes,
                                          approver=policy.approver(ask), config=config, sink=sink,
                                          trace_dir=str(trace_path.with_suffix("")), detector=cfg.detector))
        tools.register(apply_changes_tool(root, changes))

    agent = Agent(
        cfg.router,
        tools,
        config,
        approver=policy.approver(ask),
        detector=cfg.detector,
        trace=Trace(trace_path),
        on_delta=print_delta,
        on_tool=print_tool,
        on_route=print_route,
        instructions=load_instructions(root) + [f for f in [skills_index(skills)] if f] + repo_map_block,
        session=session,
        hooks=hooks,
    )
    if review:
        review.lead = agent
    if cfg.raw.get("lessons", {}).get("enabled", False):
        attach_lessons(agent, LessonBook(cfg.raw["lessons"].get("path", ".harness/lessons.jsonl")))
    if resumed:
        agent.restore(resumed)
    providers = ", ".join(f"{p.id}:{p.model}({p.clearance})" for p in cfg.router.providers)
    print(f"providers: {providers}  default: {cfg.router.default_provider.id}  floor: {floor}")
    net_s = f" +hosts({', '.join(allow_hosts)})" if proxy else (" +network" if network else "")
    print(f"workspace: {root.resolve()}  sandbox: {sandbox}{net_s}  trace: {trace_path}")
    print(f"session: {session.id}" + (f" (resumed, {len(agent.transcript)} messages, level={agent.level})"
                                       if resumed else "") + f"   resume later with --resume {session.id}")
    if agent.system != config.system:
        print("loaded project instructions (AGENTS.md)")
    hooks.fire("SessionStart")
    print(f"mode: {policy.mode}  checkpoints: {'on' if checkpointer else 'off'}")
    print("commands: /mode [default|auto-edit|plan|yolo]  /checkpoints  /restore N  /history  /fork N  /best N task  "
          "/tokens  /level  "
          "Ctrl-C interrupts  Ctrl-D quits")
    verify_cmd = cfg.raw.get("verify", {}).get("command")

    def make_attempt(ws: Path, i: int) -> Agent:
        h = HookManager(cwd=ws)
        g = verify_gate(cfg.raw.get("verify", {}), ws, shell)
        if g:
            h.register("Stop", g, name="verify")
        # Start at the conversation's level: the attempt must not go where
        # the lead could not.
        return Agent(cfg.router, default_registry(Workspace(ws), shell),
                     AgentConfig(floor=max(floor, agent.level, agent.residual),
                                 risk_assessment=config.risk_assessment),
                     approver=policy.approver(ask), detector=cfg.detector,
                     trace=Trace(trace_path.with_name(f"{trace_path.stem}-best{i}.jsonl")),
                     on_delta=print_delta, on_tool=print_tool, on_route=print_route,
                     instructions=load_instructions(ws), hooks=h)

    def best(n: int, task: str) -> None:
        if not verify_cmd:
            print("/best needs a [verify] command in the config (it decides which attempt to keep)")
            return
        if checkpointer:
            checkpointer.snapshot(f"before /best {n}: {task[:60]}")
        res = best_of(n, make_attempt, task, root, check=verify_cmd, shell=shell,
                      on_attempt=lambda a: print(f"\n{BOLD}[attempt {a.index}/{n}] "
                                                 f"{'pass' if a.passed else 'fail'}"
                                                 f"{'' if a.passed else f' ({a.failures} failing)'}"
                                                 f"{' ' + a.error if a.error else ''}{RESET}"))
        for a in res.attempts:  # the lead now holds what the attempts saw
            if a.result:
                agent.level = max(agent.level, a.result.level)
                agent.residual = max(agent.residual, a.result.level)
        if agent.session:
            agent.session.level(agent.level, "best-of attempts", agent.residual)
        if res.chosen:
            text = res.chosen.result.final_text if res.chosen.result else ""
            print(f"\nkept attempt {res.chosen.index} ({'checks pass' if res.passed else 'fewest failures'}); "
                  f"{len(res.attempts)} run")
            agent.pending_notes.append(
                f"the user ran {len(res.attempts)} separate attempts at: {task!r}. Attempt {res.chosen.index} "
                f"was applied to the workspace ({'checks pass' if res.passed else 'checks still fail'}). "
                f"Its summary: {text[:1500]}")
        else:
            print("\nno attempt finished; the workspace is unchanged")

    try:
        if broker:
            from harness.tui import run_tui

            run_tui(agent, broker, root.resolve(), lambda t: handle_command(t, agent, policy, checkpointer, best), sink)
        else:
            repl(agent, policy, checkpointer, sink, best, root.resolve())
    finally:
        if mcp:
            mcp.close()
        if diagnostics:
            diagnostics.close()


def handle_command(task: str, agent: Agent, policy: PermissionPolicy, checkpointer, best=None) -> bool:
    """Slash commands shared by the REPL and the TUI. True if `task` was one."""
    if task == "/tokens":
        n = agent.count_context_tokens() if agent.transcript else 0
        print("not supported by this provider" if n is None else f"next request input: {n:,} tokens")
        return True
    if task.startswith("/mode"):
        parts = task.split()
        if len(parts) == 2:
            try:
                policy.set_mode(parts[1])
            except ValueError as exc:
                print(exc)
        print(f"mode: {policy.mode}")
        return True
    if task == "/checkpoints":
        cps = checkpointer.list() if checkpointer else []
        for cp in cps:
            print(f"  #{cp.index:<3} {time.strftime('%H:%M:%S', time.localtime(cp.when))}  {cp.label}")
        print("" if cps else "no checkpoints yet")
        return True
    if task.startswith("/restore"):
        parts = task.split()
        if not checkpointer or len(parts) != 2 or not parts[1].isdigit():
            print("usage: /restore N   (see /checkpoints)")
            return True
        if input(f"Restore workspace files to checkpoint #{parts[1]}? Current state is saved first. [y/N] "
                 ).strip().lower() not in {"y", "yes"}:
            return True
        try:
            cp = checkpointer.restore(int(parts[1]))
        except ValueError as exc:
            print(exc)
            return True
        print(f"restored to: {cp.label}  (undo with /restore 2)")
        agent.pending_notes.append(f"the user restored the workspace files to the checkpoint "
                                   f"'{cp.label}'. Files may differ from what you last saw; re-read them.")
        return True
    if task.startswith("/best"):
        parts = task.split(maxsplit=2)
        if len(parts) < 3 or not parts[1].isdigit() or not best:
            print("usage: /best N <task>   (N separate attempts, keep the first that passes [verify])")
            return True
        try:
            best(int(parts[1]), parts[2])
        except KeyboardInterrupt:
            print("\n[interrupted]")
        return True
    if task == "/history":
        for n, i in enumerate(agent.user_turns(), 1):
            m = agent.transcript[i]
            text = m.text.splitlines()[0][:90] if isinstance(m, UserMessage) and m.text else ""
            print(f"  {n:>3}  {text}")
        print("" if agent.user_turns() else "no turns yet")
        return True
    if task.startswith("/fork"):
        parts = task.split()
        turns = agent.user_turns()
        if len(parts) != 2 or not parts[1].isdigit() or not 1 <= int(parts[1]) <= len(turns):
            print(f"usage: /fork N   (1..{len(turns)}, see /history): continue in a new session from just "
                  "before your turn N; this session stays as it is")
            return True
        upto = turns[int(parts[1]) - 1]
        old = agent.session
        store = SessionStore(old.path.parent) if old else SessionStore()
        meta = {}
        if old and old.path.exists():
            meta = {k: v for k, v in store.load(old.id).meta.items() if k not in ("type", "ts")}
        new = store.fork(agent.transcript, upto, agent.level, agent.residual,
                         **{**meta, "forked_from": old.id if old else None, "fork_turn": int(parts[1])})
        agent.branch(upto, new)
        print(f"branched before turn {parts[1]}: new session {new.id}"
              + (f" (the old one is still there: --resume {old.id})" if old else "")
              + ("\nfiles were not rolled back; use /checkpoints and /restore N for that" if checkpointer else ""))
        return True
    if task == "/level":
        print(f"conversation level: {agent.level}")
        return True
    return False


def repl(agent: Agent, policy: PermissionPolicy, checkpointer, sink: UsageSink, best=None,
         root: Path | None = None) -> None:
    root = root or Path.cwd()
    while True:
        try:
            task = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not task:
            continue
        if handle_command(task, agent, policy, checkpointer, best):
            continue
        _reset_stream()
        task, images, notes = expand_mentions(task, root)
        for n in notes:
            print(f"{DIM}[{n}]{RESET}")
        sub_tokens, sub_cost = sink.usage.total, sink.cost_usd
        try:
            result = agent.run(task, images)
        except KeyboardInterrupt:
            print("\n[interrupted]")
            continue
        except Exception as exc:  # API errors (rate limits, bad model id ...): report, keep the REPL
            status = getattr(exc, "status_code", None)
            print(f"\n{BOLD}[error]{RESET} {type(exc).__name__}{f' {status}' if status else ''}: {str(exc)[:400]}")
            if status == 429:
                print("rate limited - wait a bit and retry, or raise max_retries for this provider.")
            continue
        u = result.usage
        sub_tokens, sub_cost = sink.usage.total - sub_tokens, sink.cost_usd - sub_cost
        if result.stop_reason == "blocked_by_hook":
            print(f"\n{BOLD}[blocked by hook]{RESET} {result.final_text}")
        elif result.stop_reason == "blocked":
            print(f"\n{BOLD}[blocked]{RESET} {result.final_text}")
        elif result.stop_reason == "interrupted":
            print(f"\n{BOLD}[interrupted]{RESET} running commands were stopped; the conversation continues.")
            continue
        elif result.stop_reason == "stuck":
            print(f"\n{BOLD}[stuck]{RESET} the agent kept repeating the same call with the same result.")
        elif result.stop_reason == "max_tokens":
            print(f"\n{BOLD}[max_tokens]{RESET} the model hit its output limit"
                  + (" before answering (often: a reasoning model thinking too long). Raise max_tokens "
                     "or set reasoning_effort = \"low\" for this provider." if not result.final_text else "."))
        cost = result.cost_usd
        cost_s = f" | ${cost + sub_cost:.4f}" if cost is not None and sink.cost_known else " | cost unknown"
        if sub_tokens:
            cost_s += f" (sub-agents: {sub_tokens:,} tok)"
        print(f"\n\n[{result.stop_reason} | {'+'.join(result.providers_used) or '-'} | level={result.level} "
              f"| turns={result.turns} | in={u.input_tokens} cache_read={u.cache_read_input_tokens} "
              f"out={u.output_tokens}{cost_s}]")


if __name__ == "__main__":
    main()
