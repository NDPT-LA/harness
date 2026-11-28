"""Built-in tools: a minimal coding-agent toolset confined to one workspace."""

from __future__ import annotations

import fnmatch
import os
import re
import signal
import subprocess
import threading
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from harness.tools.base import Tool, ToolContext, ToolError, ToolOutcome, ToolRegistry

MAX_OUTPUT_CHARS = 20_000
SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
             ".pytest_cache", ".ruff_cache", "dist", "build", ".tox", ".idea", ".vscode"}
INSTRUCTION_FILES = ("AGENTS.md",)
MAX_INSTRUCTIONS_CHARS = 32_000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the head and the tail: the end of a test run or a stack trace is
    usually the part that matters."""
    if len(text) <= limit:
        return text
    head, tail = text[: limit * 3 // 4], text[-(limit // 4):]
    return f"{head}\n...[truncated {len(text) - len(head) - len(tail)} chars]...\n{tail}"


class Workspace:
    """Every file path the model gives is resolved inside this root.

    Also tracks which AGENTS.md files the model has been shown, so a nested
    AGENTS.md is delivered "just in time" the first time a tool touches its
    directory (like Gemini CLI). The root AGENTS.md goes in the system prompt
    instead (see harness.instructions).
    """

    def __init__(self, root: str | Path, instruction_files: tuple[str, ...] = INSTRUCTION_FILES,
                 max_output: int = MAX_OUTPUT_CHARS):
        self.root = Path(root).resolve()
        # Per-result cap. Raise it when the agent offloads long results
        # (AgentConfig.offload_chars): the store then keeps everything.
        self.max_output = max_output
        self.instruction_files = instruction_files
        self._seen_instructions: set[Path] = {self.root / name for name in instruction_files}

    def resolve(self, rel: str) -> Path:
        path = (self.root / rel).resolve()
        if path != self.root and self.root not in path.parents:
            raise ToolError(f"Path escapes the workspace: {rel}")
        return path

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.root)) if path != self.root else "."

    def jit_instructions(self, path: Path) -> str:
        """AGENTS.md files between the root and `path` not yet shown to the model."""
        start = path if path.is_dir() else path.parent
        dirs = [start, *start.parents]
        found = []
        for d in reversed(dirs):  # outermost first
            if d != self.root and self.root not in d.parents:
                continue
            for name in self.instruction_files:
                f = d / name
                if f.is_file() and f not in self._seen_instructions:
                    self._seen_instructions.add(f)
                    text = f.read_text(errors="replace")[:MAX_INSTRUCTIONS_CHARS]
                    found.append(f'<instructions path="{self.rel(f)}">\n{text}\n</instructions>')
        if not found:
            return ""
        return ("\n\n[Project instructions for this directory - follow them for files under it]\n"
                + "\n".join(found))

    def iter_files(self, base: Path):
        for p in sorted(base.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(self.root).parts):
                continue
            if p.is_file():
                yield p


_SECRET_ENV = re.compile(r"(?i)(KEY|TOKEN|SECRET|PASSW|PWD|CREDENTIAL|AUTH|COOKIE|SESSION|PRIVATE|_DSN|DATABASE_URL"
                         r"|CONNECTION_STRING)")
_SAFE_ENV = {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR", "TZ",
             "PWD", "VIRTUAL_ENV", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "UV_CACHE_DIR", "XDG_CACHE_HOME",
             "GOPATH", "CARGO_HOME", "RUSTUP_HOME", "NVM_DIR", "JAVA_HOME"}


def scrubbed_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment shell commands get: never the harness's own secrets.

    Commands inherit nothing that looks like a credential (API keys loaded from
    .env, tokens, passwords, connection strings), so `env` or a malicious
    script cannot read them. Like Codex, which rebuilds the environment from
    an allowlist. Names outside the safe list are kept unless they look secret.
    """
    import os

    src = os.environ if environ is None else environ
    return {k: v for k, v in src.items() if k in _SAFE_ENV or not _SECRET_ENV.search(k)}


# Commands run in their own process group, so stopping one (timeout, Ctrl-C)
# stops everything it started - `npm test` spawns node, a sandbox wraps sh.
_LIVE: set[subprocess.Popen] = set()
_LIVE_LOCK = threading.Lock()


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def kill_running() -> int:
    """Stop every foreground command still running (e.g. after Ctrl-C)."""
    with _LIVE_LOCK:
        procs = list(_LIVE)
    for p in procs:
        _kill_group(p)
    return len(procs)


def run_process(argv: list[str], cwd: Path, env: dict[str, str], timeout: int) -> tuple[int | None, str, str]:
    """Run to completion; (None, partial out, err) on timeout. Ctrl-C stops the whole group and re-raises."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, text=True, errors="replace", start_new_session=True)
    with _LIVE_LOCK:
        _LIVE.add(proc)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, err = proc.communicate()
        return None, out or "", err or ""
    except BaseException:  # KeyboardInterrupt: never leave the command running
        _kill_group(proc)
        raise
    finally:
        with _LIVE_LOCK:
            _LIVE.discard(proc)


def _rg_binary() -> str | None:
    import shutil

    path = shutil.which("rg")
    return path if path and os.access(path, os.X_OK) else None


def _ripgrep(workspace: Workspace, base: Path, args: Any) -> tuple[list[str], bool] | None:
    """grep through ripgrep when it is installed (much faster on large trees).
    Same semantics as the Python scan: hidden and ignored files included,
    SKIP_DIRS excluded, Python-compatible regexes via PCRE2 when available.
    Returns None to fall back to the Python scan (no rg, or rg rejected the
    pattern)."""
    rg = _rg_binary()
    if not rg:
        return None
    cmd = [rg, "--line-number", "--no-heading", "--color", "never", "--hidden", "--no-ignore"]
    if args.ignore_case:
        cmd.append("--ignore-case")
    for d in SKIP_DIRS:
        cmd += ["--glob", f"!**/{d}/**"]
    if args.glob and "/" not in args.glob:
        cmd += ["--glob", args.glob]  # a name glob narrows rg's walk; path globs are applied below
    cmd += ["--pcre2", "-e", args.pattern, "--", workspace.rel(base)]
    run: dict[str, Any] = dict(capture_output=True, text=True, errors="replace", timeout=60, cwd=workspace.root)
    try:
        proc = subprocess.run(cmd, **run)
        if proc.returncode == 2 and "pcre2" in proc.stderr.lower():  # rg built without PCRE2
            cmd.remove("--pcre2")
            proc = subprocess.run(cmd, **run)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode not in (0, 1):
        return None
    hits: list[str] = []
    truncated = False

    def order(line: str) -> tuple[str, int]:
        path, _, rest = line.partition(":")
        n = rest.partition(":")[0]
        return path, int(n) if n.isdigit() else 0

    for line in sorted(proc.stdout.splitlines(), key=order):
        path, _, rest = line.partition(":")
        try:
            full = (workspace.root / path).resolve()
            rel = workspace.rel(full)
        except ValueError:
            continue
        if args.glob and not _glob_match(rel, full.name, args.glob):
            continue
        if len(hits) >= args.max_results:
            truncated = True
            break
        lineno, _, text = rest.partition(":")
        hits.append(f"{rel}:{lineno}: {text[:300]}")
    return hits, truncated


class ShellRunner(Protocol):
    def argv(self, command: str, root: Path) -> list[str]: ...


class LocalShell:
    """Runs on your machine. Only as safe as the permission policy."""

    def argv(self, command: str, root: Path) -> list[str]:
        return ["/bin/sh", "-c", command]


class DockerShell:
    """Runs each command in a throwaway container.

    - only the workspace is mounted (at /workspace), nothing else of the host
    - no network by default, so a malicious command cannot exfiltrate data
    - memory / CPU / process limits; container removed after each command
    """

    def __init__(self, image: str = "python:3.11-slim", network: bool = False):
        self.image = image
        self.network = network

    def argv(self, command: str, root: Path) -> list[str]:
        return [
            "docker", "run", "--rm", "-i",
            "--network", "bridge" if self.network else "none",
            "--memory", "1g", "--cpus", "1", "--pids-limit", "256",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-v", f"{root}:/workspace", "-w", "/workspace",
            self.image, "sh", "-c", command,
        ]


SEATBELT_PROFILE = """
(version 1)
(allow default)

; Writes: only the workspace and temp dirs. .git stays read-only.
(deny file-write*)
(allow file-write*
    (subpath (param "WORKSPACE"))
    (subpath "/private/tmp")
    (subpath "/private/var/folders")
    (literal "/dev/null") (literal "/dev/stdout") (literal "/dev/stderr") (literal "/dev/tty")
    (regex #"^/dev/fd/"))
(deny file-write* (subpath (string-append (param "WORKSPACE") "/.git")))

; Reads: no credentials or other private files from the home directory.
(deny file-read*
    (subpath (string-append (param "HOME") "/.ssh"))
    (subpath (string-append (param "HOME") "/.aws"))
    (subpath (string-append (param "HOME") "/.gnupg"))
    (subpath (string-append (param "HOME") "/.config"))
    (subpath (string-append (param "HOME") "/.docker"))
    (subpath (string-append (param "HOME") "/.kube"))
    (subpath (string-append (param "HOME") "/Library/Keychains"))
    (literal (string-append (param "HOME") "/.netrc"))
    (literal (string-append (param "HOME") "/.npmrc"))
    (literal (string-append (param "HOME") "/.pypirc")))
%NETWORK%
"""

DENY_NETWORK = """
; Network: none, except local unix sockets.
(deny network*)
(allow network* (local unix-socket) (remote unix-socket))
"""

PROXY_ONLY_NETWORK = DENY_NETWORK + """; ...and the harness's egress proxy, which enforces the host allowlist.
(allow network-outbound (remote ip "localhost:%PROXY_PORT%"))
"""


class SeatbeltShell:
    """macOS sandbox via `sandbox-exec` (the mechanism Codex CLI and Gemini CLI
    use). Lighter than Docker - no container, the host toolchain still works -
    but the kernel enforces: writes only inside the workspace (and temp),
    `.git` read-only, credential directories unreadable, no network by default.
    """

    def __init__(self, network: bool = False, proxy: Any = None):
        """`proxy`: a harness.netproxy.EgressProxy; network then goes only
        through it (host allowlist), whatever `network` says."""
        self.network = network
        self.proxy = proxy

    @staticmethod
    def available() -> bool:
        return Path("/usr/bin/sandbox-exec").exists()

    @property
    def extra_env(self) -> dict[str, str]:
        return self.proxy.env() if self.proxy else {}

    def profile(self) -> str:
        if self.proxy:
            net = PROXY_ONLY_NETWORK.replace("%PROXY_PORT%", str(int(self.proxy.port)))
        else:
            net = "" if self.network else DENY_NETWORK
        return SEATBELT_PROFILE.replace("%NETWORK%", net)

    def argv(self, command: str, root: Path) -> list[str]:
        return [
            "/usr/bin/sandbox-exec", "-p", self.profile(),
            "-D", f"WORKSPACE={root.resolve()}",
            "-D", f"HOME={Path.home().resolve()}",
            "/bin/sh", "-c", command,
        ]


CREDENTIAL_DIRS = (".ssh", ".aws", ".gnupg", ".config", ".docker", ".kube")
CREDENTIAL_FILES = (".netrc", ".npmrc", ".pypirc")


class BubblewrapShell:
    """Linux sandbox via bubblewrap (`bwrap`, as used by Flatpak and Codex
    CLI on Linux): the same guarantees as SeatbeltShell, built from mount
    namespaces instead of a policy file -
    - the whole filesystem read-only, except the workspace and a private /tmp;
    - `.git` re-mounted read-only inside the workspace;
    - credential directories and files replaced by empty ones;
    - no network unless enabled (a new network namespace has only loopback);
    - the sandbox dies with the harness, in its own session.
    The egress allowlist proxy needs Seatbelt: a network namespace cannot
    reach a proxy on the host's loopback.
    """

    def __init__(self, network: bool = False, bwrap: str = "bwrap"):
        self.network = network
        self.bwrap = bwrap

    @staticmethod
    def available(bwrap: str = "bwrap") -> bool:
        import shutil

        exe = shutil.which(bwrap)
        if not exe:
            return False
        try:  # user namespaces can be disabled (e.g. Ubuntu's AppArmor restriction)
            return subprocess.run([exe, "--ro-bind", "/", "/", "--unshare-all", "true"],
                                  capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def argv(self, command: str, root: Path) -> list[str]:
        root = root.resolve()
        home = Path.home().resolve()
        args = [self.bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                "--bind", str(root), str(root)]
        if (root / ".git").exists():
            args += ["--ro-bind", str(root / ".git"), str(root / ".git")]
        for d in CREDENTIAL_DIRS:
            p = home / d
            if p.is_dir() and root != p and p not in root.parents:
                args += ["--tmpfs", str(p)]
        for f in CREDENTIAL_FILES:
            if (home / f).is_file():
                args += ["--ro-bind", "/dev/null", str(home / f)]
        args += ["--unshare-all"] + (["--share-net"] if self.network else [])
        args += ["--die-with-parent", "--new-session", "--chdir", str(root), "/bin/sh", "-c", command]
        return args


SANDBOX_MODES = ("auto", "none", "seatbelt", "bubblewrap", "docker")


def resolve_sandbox(mode: str) -> str:
    """'auto': Seatbelt on macOS, bubblewrap on Linux when usable, else none."""
    if mode != "auto":
        return mode
    if SeatbeltShell.available():
        return "seatbelt"
    if BubblewrapShell.available():
        return "bubblewrap"
    return "none"


def make_shell(mode: str, network: bool = False, proxy: Any = None) -> ShellRunner:
    mode = resolve_sandbox(mode)
    if mode not in SANDBOX_MODES:
        raise ValueError(f"unknown sandbox mode {mode!r}; choose from {', '.join(SANDBOX_MODES)}")
    if proxy is not None and mode != "seatbelt":
        raise ValueError("an egress allowlist (allow_hosts) needs the seatbelt sandbox")
    if mode == "seatbelt":
        if not SeatbeltShell.available():
            raise ValueError("seatbelt sandbox needs macOS (/usr/bin/sandbox-exec)")
        return SeatbeltShell(network=network, proxy=proxy)
    if mode == "bubblewrap":
        if not BubblewrapShell.available():
            raise ValueError("bubblewrap sandbox needs a working `bwrap` (Linux, user namespaces enabled)")
        return BubblewrapShell(network=network)
    if mode == "docker":
        return DockerShell(network=network)
    return LocalShell()


class ListDirInput(BaseModel):
    path: str = Field(".", description="Directory relative to the workspace root.")


class ReadFileInput(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")


class WriteFileInput(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")
    content: str = Field(description="Full new contents of the file.")


class EditFileInput(BaseModel):
    path: str = Field(description="File path relative to the workspace root.")
    old_string: str = Field(description="Exact text to replace, including whitespace and indentation. "
                                        "Must match exactly once unless replace_all is true.")
    new_string: str = Field(description="Replacement text.")
    replace_all: bool = Field(False, description="Replace every occurrence instead of exactly one.")


class GrepInput(BaseModel):
    pattern: str = Field(description="Python regular expression to search for.")
    path: str = Field(".", description="File or directory to search, relative to the workspace root.")
    glob: str | None = Field(None, description="Only search files matching this glob, either a file name "
                                               "('*.py') or a path ('src/**/*.py').")
    ignore_case: bool = False
    max_results: int = Field(100, ge=1, le=1000)


class GlobInput(BaseModel):
    pattern: str = Field(description="Glob relative to the workspace root, e.g. 'src/**/*.py' or '*.md'.")


class RunShellInput(BaseModel):
    command: str = Field(description="Shell command, run with the workspace root as cwd.")
    timeout_s: int = Field(60, ge=1, le=600)


def _glob_match(rel: str, name: str, pattern: str) -> bool:
    """Match a file-name glob ('*.py') or a path glob ('app/**/*.py', 'app/net/x.py').

    Models pass both kinds; matching only the name made path globs silently
    match nothing (found by the eval suite: 'no matches' sent the model on
    long detours). `**/` may also match zero directories."""
    pattern = pattern.lstrip("./")
    if "/" not in pattern:
        return fnmatch.fnmatch(name, pattern)
    variants = {pattern}
    while any("**/" in v for v in variants):
        variants = {w for v in variants for w in (v.replace("**/", "", 1), v.replace("**/", "*/", 1))} | {
            v for v in variants if "**/" not in v}
        if len(variants) > 64:
            break
    return any(fnmatch.fnmatch(rel, v) for v in variants | {pattern})


def default_registry(workspace: Workspace, shell: ShellRunner | None = None) -> ToolRegistry:
    shell = shell or LocalShell()

    def with_instructions(text: str, path: Path) -> str:
        return text + workspace.jit_instructions(path)

    def list_dir(args: ListDirInput) -> str:
        path = workspace.resolve(args.path)
        if not path.is_dir():
            raise ToolError(f"Not a directory: {args.path}")
        entries = sorted(path.iterdir())
        lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries]
        return with_instructions("\n".join(lines) or "(empty)", path)

    def read_file(args: ReadFileInput) -> str:
        path = workspace.resolve(args.path)
        if not path.is_file():
            raise ToolError(f"File not found: {args.path}")
        return with_instructions(_truncate(path.read_text(errors="replace"), workspace.max_output), path)

    def write_file(args: WriteFileInput) -> str:
        path = workspace.resolve(args.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args.content)
        return with_instructions(f"Wrote {len(args.content)} chars to {args.path}", path)

    def edit_file(args: EditFileInput) -> str:
        path = workspace.resolve(args.path)
        if not path.is_file():
            raise ToolError(f"File not found: {args.path}. Use write_file to create a new file.")
        if not args.old_string:
            raise ToolError("old_string must not be empty")
        if args.old_string == args.new_string:
            raise ToolError("old_string and new_string are identical")
        text = path.read_text()
        count = text.count(args.old_string)
        if count == 0 and not args.replace_all:
            from harness.tools.fuzzy import fuzzy_replace

            new_text, m = fuzzy_replace(text, args.old_string, args.new_string)
            if new_text is not None and not isinstance(m, int):
                path.write_text(new_text)
                return with_instructions(
                    f"Edited {args.path}: 1 replacement at line {m.start + 1} "
                    f"(matched ignoring {m.how.replace('-', ' ')}"
                    f"{'; replacement re-indented' if m.how == 'indentation' else ''}). Copy old_string "
                    "exactly next time.", path)
            if isinstance(m, int) and m:
                raise ToolError(f"old_string not found exactly in {args.path}, and it matches {m} places when "
                                "whitespace is ignored. Add surrounding lines to make it unique.")
        if count == 0:
            raise ToolError(f"old_string not found in {args.path}. Read the file and copy the text exactly, "
                            "including indentation.")
        if count > 1 and not args.replace_all:
            raise ToolError(f"old_string appears {count} times in {args.path}. Add surrounding lines to make "
                            "it unique, or set replace_all.")
        path.write_text(text.replace(args.old_string, args.new_string))
        line = text[: text.index(args.old_string)].count("\n") + 1
        n = count if args.replace_all else 1
        return with_instructions(f"Edited {args.path}: {n} replacement(s), first at line {line}", path)

    def grep(args: GrepInput, ctx: ToolContext) -> ToolOutcome:
        base = workspace.resolve(args.path)
        try:
            rx = re.compile(args.pattern, re.IGNORECASE if args.ignore_case else 0)
        except re.error as exc:
            raise ToolError(f"Invalid regex: {exc}")
        fast = _ripgrep(workspace, base, args)
        if fast is not None:
            hits, truncated = fast
            level = 0
            if ctx.path_level:
                for rel in {h.split(":", 1)[0] for h in hits}:
                    level = max(level, ctx.path_level(rel))
            out = "\n".join(hits) or "(no matches)"
            if truncated:
                out += f"\n...[stopped at {args.max_results} matches; narrow the pattern or path]"
            return ToolOutcome(_truncate(out, workspace.max_output), level=level)
        files = [base] if base.is_file() else list(workspace.iter_files(base))
        hits, level, truncated = [], 0, False
        for f in files:
            if args.glob and not _glob_match(workspace.rel(f), f.name, args.glob):
                continue
            try:
                text = f.read_text()
            except (UnicodeDecodeError, OSError):
                continue  # binary or unreadable
            rel = workspace.rel(f)
            matched = False
            for i, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    if len(hits) >= args.max_results:
                        truncated = True
                        break
                    hits.append(f"{rel}:{i}: {line[:300]}")
                    matched = True
            if matched and ctx.path_level:
                # Content came from this file: carry its path-based sensitivity.
                level = max(level, ctx.path_level(rel))
            if truncated:
                break
        out = "\n".join(hits) or "(no matches)"
        if truncated:
            out += f"\n...[stopped at {args.max_results} matches; narrow the pattern or path]"
        return ToolOutcome(_truncate(out, workspace.max_output), level=level)

    def glob(args: GlobInput) -> str:
        if Path(args.pattern).is_absolute() or ".." in Path(args.pattern).parts:
            raise ToolError("Pattern must be relative to the workspace and stay inside it")
        matches = []
        for p in sorted(workspace.root.glob(args.pattern)):
            rel_parts = p.relative_to(workspace.root).parts
            if any(part in SKIP_DIRS for part in rel_parts) or not p.is_file():
                continue
            matches.append(workspace.rel(p))
            if len(matches) >= 500:
                matches.append("...[truncated at 500 files]")
                break
        return "\n".join(matches) or "(no files)"

    def run_shell(args: RunShellInput) -> str:
        code, stdout, stderr = run_process(shell.argv(args.command, workspace.root), workspace.root,
                                           {**scrubbed_env(), **getattr(shell, "extra_env", {})}, args.timeout_s)
        if code is None:
            raise ToolError(f"Command timed out after {args.timeout_s}s (its processes were stopped). For servers "
                            "or watchers use bg_start.\n--- output so far ---\n" + _truncate(stdout + stderr, 4000))
        out = f"exit_code={code}\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        return _truncate(out, workspace.max_output)

    registry = ToolRegistry()
    registry.register(Tool("list_dir", "List entries of a directory in the workspace.", ListDirInput, list_dir))
    registry.register(Tool("read_file", "Read a UTF-8 text file from the workspace.", ReadFileInput, read_file))
    registry.register(Tool(
        "grep", "Search file contents with a regular expression. Returns path:line: text. Use it to find "
        "definitions and usages instead of reading many files.", GrepInput, grep, wants_context=True))
    registry.register(Tool("glob", "Find files by name pattern, e.g. 'src/**/*.py'.", GlobInput, glob))
    registry.register(Tool(
        "edit_file", "Replace an exact string in an existing file. Prefer this over write_file for changes "
        "to existing files: read the file first and copy old_string exactly.", EditFileInput, edit_file,
        requires_approval=True, trusted_output=True))
    registry.register(Tool(
        "write_file", "Create a new file or completely overwrite one. For small changes to an existing file "
        "use edit_file.", WriteFileInput, write_file, requires_approval=True, trusted_output=True))
    from harness.tools.patch import apply_patch_tool

    registry.register(apply_patch_tool(workspace))
    registry.register(Tool(
        "run_shell", "Run a shell command in the workspace and return exit code, stdout and stderr.",
        RunShellInput, run_shell, requires_approval=True))
    return registry
