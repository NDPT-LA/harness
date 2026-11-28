"""Permission policy: decide allow / ask / deny for each tool call.

Rules are checked in order; the first match wins. A rule matches a tool name
and a glob over the call's "subject" (the shell command, or the file path).

    ALLOW  run without asking (safe, read-only things like `pytest`, `git diff`)
    ASK    ask the human
    DENY   refuse, and tell the model why so it does not just retry

Key subtlety: a shell command containing `;`, `&&`, `|`, `$(`, backticks or
redirects is never auto-allowed - `ls; rm -rf ~` starts with `ls`.
"""

from __future__ import annotations

import fnmatch
import inspect
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class Rule:
    tool: str  # tool name or "*"
    pattern: str  # glob over the subject
    decision: Decision


# Anything that chains, substitutes, or redirects - cannot be judged by prefix.
_SHELL_META = re.compile(r"[;&|`<>]|\$\(|\n")


def subject_of(tool: str, tool_input: dict[str, Any]) -> str:
    if tool == "run_shell":
        return str(tool_input.get("command", "")).strip()
    if "path" in tool_input:
        return str(tool_input["path"])
    return ""


DEFAULT_RULES: list[Rule] = [
    # Hard denies first.
    Rule("run_shell", "sudo *", Decision.DENY),
    Rule("run_shell", "rm -rf /*", Decision.DENY),
    Rule("run_shell", "*curl * | *sh*", Decision.DENY),
    Rule("write_file", ".git/*", Decision.DENY),
    Rule("edit_file", ".git/*", Decision.DENY),
    # Read-only / test commands are fine.
    # Note: no `cat *` / `ls *` - the shell is not confined to the workspace
    # like read_file is, so `cat ~/.ssh/id_rsa` would sail through.
    Rule("run_shell", "ls", Decision.ALLOW),
    Rule("run_shell", "pwd", Decision.ALLOW),
    Rule("run_shell", "pytest*", Decision.ALLOW),
    Rule("run_shell", "python -m pytest*", Decision.ALLOW),
    Rule("run_shell", "git status*", Decision.ALLOW),
    Rule("run_shell", "git diff*", Decision.ALLOW),
    Rule("run_shell", "git log*", Decision.ALLOW),
    # Everything else that needs approval: ask.
    Rule("*", "*", Decision.ASK),
]


MODES = ("default", "auto-edit", "plan", "yolo")
EDIT_TOOLS = {"edit_file", "write_file"}


def rules_from_config(entries: list[dict[str, Any]]) -> list[Rule]:
    """[[permissions.rules]] entries: tool (glob), pattern (glob, default "*"), decision."""
    rules = []
    for e in entries:
        unknown = set(e) - {"tool", "pattern", "decision"}
        if unknown:
            raise ValueError(f"unknown permission rule key(s): {sorted(unknown)}")
        rules.append(Rule(e.get("tool", "*"), e.get("pattern", "*"), Decision(e["decision"].lower())))
    return rules


@dataclass
class PermissionPolicy:
    """Rules first (config rules before the defaults), then the mode adjusts:

        default    rules as written
        auto-edit  file edits that would ASK are allowed; shell still asks
        plan       read-only: every tool that needs approval is refused
        yolo       everything that would ASK is allowed (DENY rules still hold)
    """

    rules: list[Rule] = field(default_factory=lambda: list(DEFAULT_RULES))
    mode: str = "default"
    # With the agent's risk_assessment on: calls that would ASK are allowed when
    # the model rated them strictly below this ("medium" -> only "low" passes).
    # "unknown" (no rating) always asks. None disables. The model's rating is a
    # convenience, not a security boundary - deny rules, compound-command checks
    # and the sandbox still apply.
    auto_allow_below: str | None = None

    def __post_init__(self) -> None:
        self.set_mode(self.mode)
        if self.auto_allow_below not in (None, "medium", "high"):
            raise ValueError("auto_allow_below must be 'medium' (allow low) or 'high' (allow low and medium)")

    @classmethod
    def from_config(cls, section: dict[str, Any]) -> "PermissionPolicy":
        return cls(rules_from_config(section.get("rules", [])) + list(DEFAULT_RULES),
                   mode=section.get("mode", "default"),
                   auto_allow_below=section.get("auto_allow_below"))

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose from {', '.join(MODES)}")
        self.mode = mode

    def match(self, tool: str, tool_input: dict[str, Any]) -> tuple[Decision, Rule | None]:
        subject = subject_of(tool, tool_input)
        for rule in self.rules:
            if not fnmatch.fnmatchcase(tool, rule.tool):
                continue
            if not fnmatch.fnmatchcase(subject, rule.pattern):
                continue
            if (rule.decision is Decision.ALLOW and tool == "run_shell"
                    and _SHELL_META.search(subject)):
                continue  # compound command: never auto-allow, keep looking
            return rule.decision, rule
        return Decision.ASK, None

    def decide(self, tool: str, tool_input: dict[str, Any], risk: str | None = None) -> tuple[Decision, Rule | None]:
        decision, rule = self.match(tool, tool_input)
        if decision is Decision.DENY:
            return decision, rule  # hard denies hold in every mode
        if self.mode == "plan":
            return Decision.DENY, None
        if decision is Decision.ASK and (self.mode == "yolo" or (self.mode == "auto-edit" and tool in EDIT_TOOLS)):
            return Decision.ALLOW, rule
        if decision is Decision.ASK and self._low_enough(risk):
            if not (tool == "run_shell" and _SHELL_META.search(subject_of(tool, tool_input))):
                return Decision.ALLOW, rule
        return decision, rule

    def _low_enough(self, risk: str | None) -> bool:
        order = ("low", "medium", "high")
        if not self.auto_allow_below or risk not in order:
            return False
        return order.index(risk) < order.index(self.auto_allow_below)

    def approver(self, ask: Callable[..., bool]) -> Callable[..., bool | str]:
        """Adapt the policy to the Agent's approver hook; `ask(tool, input, risk=...)` handles ASK."""

        def approve(tool: str, tool_input: dict[str, Any], risk: str | None = None) -> bool | str:
            decision, rule = self.decide(tool, tool_input, risk)
            if decision is Decision.ALLOW:
                return True
            if decision is Decision.DENY:
                if rule is None and self.mode == "plan":
                    return ("Plan mode: changes are not allowed. Investigate with read-only tools, then present "
                            "your plan; the user will switch modes to let you carry it out.")
                return (f"Blocked by policy rule ({rule.tool}: {rule.pattern!r}). Do not retry this; "
                        "choose another approach.")
            return ask(tool, tool_input, risk=risk) if takes_risk else ask(tool, tool_input)

        params = inspect.signature(ask).parameters
        takes_risk = "risk" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())
        return approve
