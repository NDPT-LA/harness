"""Whitespace-tolerant matching for edits.

Models - small ones especially - copy `old_string` with the indentation off
by a level, tabs as spaces, or trailing spaces dropped. An exact match then
fails, the model retries, often worse. When the exact match fails, this
tries, in order:
1. ignoring trailing whitespace on each line;
2. ignoring leading and trailing whitespace on each line, then re-indenting
   the replacement by the difference between the file's indentation and
   the model's.
A fuzzy match is only used when it is unique; the tool result says that
whitespace was ignored, so the model learns to copy more carefully.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Match:
    start: int  # first line index in the file
    end: int  # one past the last line
    how: str  # "exact-lines" | "trailing-whitespace" | "indentation"
    indent_from: str = ""
    indent_to: str = ""
    old: list[str] | None = None  # the model's lines, as matched
    actual: list[str] | None = None  # the file's lines they matched


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def find(lines: list[str], old: list[str]) -> list[Match]:
    while old and not old[-1].strip():
        old = old[:-1]
    while old and not old[0].strip():
        old = old[1:]
    if not old:
        return []
    n = len(old)
    out: list[Match] = []
    for how, key in (("trailing-whitespace", str.rstrip), ("indentation", str.strip)):
        want = [key(x) for x in old]
        hits = [i for i in range(len(lines) - n + 1) if [key(x) for x in lines[i:i + n]] == want]
        if hits:
            for i in hits:
                m = Match(i, i + n, how)
                if how == "indentation":
                    first = next(j for j, x in enumerate(old) if x.strip())
                    m.indent_from, m.indent_to = _indent(old[first]), _indent(lines[i + first])
                    m.old, m.actual = old, lines[i:i + n]
                out.append(m)
            return out
    return []


def reindent(new: list[str], frm: str, to: str) -> list[str]:
    out = []
    for line in new:
        if not line.strip():
            out.append(line)
        elif line.startswith(frm):
            out.append(to + line[len(frm):])
        else:
            out.append(to + line.lstrip())
    return out


def reindent_lines(new: list[str], m: Match) -> list[str]:
    """Re-indent line by line: a new line that corresponds to an old line
    (same position) gets the file's indentation for it, plus whatever extra
    indentation the model gave it relative to its own old line. Lines past
    the end fall back to the first line's shift."""
    if not m.old or not m.actual:
        return reindent(new, m.indent_from, m.indent_to)
    out = []
    for i, line in enumerate(new):
        if not line.strip():
            out.append(line)
            continue
        if i < len(m.old) and m.old[i].strip():
            mine, theirs = _indent(m.old[i]), _indent(m.actual[i])
            ind = _indent(line)
            extra = ind[len(mine):] if ind.startswith(mine) else ""
            out.append(theirs + extra + line.lstrip())
        else:
            out.extend(reindent([line], m.indent_from, m.indent_to))
    return out


def needs_reindent(m: Match) -> bool:
    return m.how == "indentation" and (m.indent_from != m.indent_to or (
        m.old is not None and m.actual is not None
        and any(_indent(a) != _indent(b) for a, b in zip(m.old, m.actual, strict=False) if a.strip())))


def fuzzy_replace(text: str, old: str, new: str) -> tuple[str, Match] | tuple[None, int]:
    """(new text, match) for a unique fuzzy match, else (None, number of matches)."""
    lines = text.split("\n")
    hits = find(lines, old.split("\n"))
    if len(hits) != 1:
        return None, len(hits)
    m = hits[0]
    repl = new.split("\n")
    while repl and not repl[-1].strip() and not old.split("\n")[-1].strip():
        repl = repl[:-1]
    if needs_reindent(m):
        repl = reindent_lines(repl, m)
    return "\n".join(lines[: m.start] + repl + lines[m.end:]), m
