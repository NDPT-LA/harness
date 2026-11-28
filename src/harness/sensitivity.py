"""Data sensitivity levels and a detector that assigns them.

Every piece of data entering the conversation (the user's task, every tool
result) is classified. The conversation's level is the maximum seen so far and
never goes down: once a secret is in the history, it is sent with every later
request. The router (router.py) uses that level to decide which providers may
receive the conversation.

Detection is layered:
- path rules: `secrets/**` -> restricted, configured per project
- content rules: regexes for credentials and personal data
- explicit: a session floor (`--level confidential`) and tool-declared levels
Regexes miss things (a paraphrased secret matches nothing), so path rules and
explicit floors are the primary control; content scanning is the safety net.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import PurePosixPath


class Level(IntEnum):
    PUBLIC = 0
    INTERNAL = 1
    CONFIDENTIAL = 2
    RESTRICTED = 3

    @classmethod
    def parse(cls, value: str | int | Level) -> Level:
        if isinstance(value, Level):
            return value
        if isinstance(value, int):
            return cls(value)
        return cls[value.strip().upper()]

    def __str__(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class ContentRule:
    name: str
    pattern: re.Pattern[str]
    level: Level
    check: Callable[[str], bool] | None = None  # extra validation on the match (e.g. Luhn)


def _luhn_ok(match: str) -> bool:
    digits = [int(c) for c in match if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


DEFAULT_CONTENT_RULES: list[ContentRule] = [
    # Credentials -> restricted
    # The whole key block (to the END line, or the end of the text), so redaction removes the key itself.
    ContentRule("private_key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"), Level.RESTRICTED),
    ContentRule("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), Level.RESTRICTED),
    ContentRule("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"), Level.RESTRICTED),
    ContentRule("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}"), Level.RESTRICTED),
    ContentRule("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), Level.RESTRICTED),
    ContentRule("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), Level.RESTRICTED),
    ContentRule("stripe_key", re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{10,}"), Level.RESTRICTED),
    # `password: x`, `api_key = "x"`, and env style `DB_PASSWORD=x`, `STRIPE_KEY=x`.
    # (No \b before the keyword: `_` is a word character, so `DB_PASSWORD` has
    # no word boundary in front of PASSWORD.)
    ContentRule("secret_assignment", re.compile(
        r"(?i)(?<![a-z])(?:[a-z0-9]+[_-])*(?:password|passwd|pwd|secret|token|"
        r"api[_-]?key|private[_-]?key|access[_-]?key|secret[_-]?key|[a-z0-9]+_key)(?![a-z])"
        r"\s*[:=]\s*['\"]?(?P<value>[^\s'\"]{6,})"), Level.RESTRICTED),
    # Personal data -> confidential
    ContentRule("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), Level.CONFIDENTIAL),
    ContentRule("vn_phone", re.compile(r"(?<!\d)(?:\+84|84|0)(?:3|5|7|8|9)\d{8}(?!\d)"), Level.CONFIDENTIAL),
    ContentRule("vn_citizen_id", re.compile(r"(?<!\d)0\d{11}(?!\d)"), Level.CONFIDENTIAL),
    ContentRule("payment_card", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), Level.CONFIDENTIAL, _luhn_ok),
]

DEFAULT_PATH_RULES: dict[str, Level] = {
    ".env": Level.RESTRICTED,
    ".env.*": Level.RESTRICTED,
    "*.pem": Level.RESTRICTED,
    "*.key": Level.RESTRICTED,
    "id_rsa*": Level.RESTRICTED,
    "id_ed25519*": Level.RESTRICTED,
    "*credentials*": Level.RESTRICTED,
    "*secret*": Level.RESTRICTED,
}


@dataclass
class Finding:
    rule: str
    level: Level
    # Content findings point at text that can be masked (see redaction.py).
    # Path rules, floors and declared levels describe the whole source:
    # masking cannot lower them.
    redactable: bool = False


@dataclass
class Span:
    start: int
    end: int
    rule: str
    level: Level


@dataclass
class Detector:
    content_rules: list[ContentRule] = field(default_factory=lambda: list(DEFAULT_CONTENT_RULES))
    path_rules: dict[str, Level] = field(default_factory=lambda: dict(DEFAULT_PATH_RULES))
    # Text that merely mentions these is ignored (e.g. allowlisted test emails).
    allow: list[str] = field(default_factory=lambda: ["example.com", "example.org", "noreply"])

    def spans(self, text: str) -> list[Span]:
        """Every sensitive match in text (the `value` group when a rule has one),
        sorted, without overlaps (the more sensitive match wins)."""
        found: list[Span] = []
        for rule in self.content_rules:
            for m in rule.pattern.finditer(text):
                hit = m.group(0)
                if any(a in hit for a in self.allow):
                    continue
                if rule.check and not rule.check(hit):
                    continue
                g = "value" if "value" in rule.pattern.groupindex and m.group("value") else 0
                found.append(Span(m.start(g), m.end(g), rule.name, rule.level))
        found.sort(key=lambda sp: (sp.start, -sp.level, -(sp.end - sp.start)))
        out: list[Span] = []
        for sp in found:
            if out and sp.start < out[-1].end:
                if sp.level > out[-1].level:
                    out[-1] = sp
                continue
            out.append(sp)
        return out

    def scan_text(self, text: str) -> list[Finding]:
        findings = []
        for rule in self.content_rules:
            for m in rule.pattern.finditer(text):
                hit = m.group(0)
                if any(a in hit for a in self.allow):
                    continue
                if rule.check and not rule.check(hit):
                    continue
                findings.append(Finding(rule.name, rule.level, redactable=True))
                break  # one hit per rule is enough
        return findings

    def scan_path(self, path: str) -> list[Finding]:
        p = PurePosixPath(path.replace("\\", "/"))
        candidates = {str(p), p.name}
        findings = []
        for pattern, level in self.path_rules.items():
            if any(fnmatch.fnmatchcase(c, pattern) for c in candidates):
                findings.append(Finding(f"path:{pattern}", level))
        return findings

    def classify_split(self, text: str = "", path: str | None = None) -> tuple[Level, Level, list[Finding]]:
        """(level, residual, findings): residual is what remains after masking
        everything content rules found - the level path rules give."""
        level, findings = self.classify(text, path)
        residual = max((f.level for f in findings if not f.redactable), default=Level.PUBLIC)
        return level, residual, findings

    def classify(self, text: str = "", path: str | None = None) -> tuple[Level, list[Finding]]:
        findings = self.scan_text(text) if text else []
        if path:
            findings += self.scan_path(path)
        level = max((f.level for f in findings), default=Level.PUBLIC)
        return level, findings
