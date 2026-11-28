"""Semantic search: find code by what it does, not by what it is called.

    semantic_search("how long to wait before retrying")
      -> svc/pacing.py:1-7 (0.71)  def next_gap(n, base=0.5): ... "Seconds to sit idle ..."

grep finds `retry` only where the word appears; the function that matters
may be called `next_gap`. Embeddings compare meaning. The pieces:
- chunks: one per function or class in Python files, overlapping line
  windows elsewhere, so a hit points at a place;
- an embedder that runs **locally** (Ollama `/api/embed`, default bge-m3,
  which also handles Vietnamese). Sending the codebase to a cloud embedding
  API would bypass the sensitivity routing, so a non-local URL must be
  allowed explicitly;
- an index in `.harness/index/`, updated by file mtime and size, holding
  vectors only (no text);
- cosine similarity in plain Python: fine for repositories of a few
  thousand chunks, no numpy needed.

Measured on a small example with bge-m3: the right function is in the top
few hits, but not reliably first - generic text embeddings rank code
loosely. Treat results as candidates to read, next to grep and the repo map.

Results declare the highest path-based level of the files they come from;
their text is classified by the agent like any other tool result.
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from harness.tools.base import Tool, ToolContext, ToolError, ToolOutcome
from harness.tools.builtin import Workspace

TEXT_SUFFIXES = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".kt", ".rb", ".php", ".cs",
                 ".c", ".h", ".cpp", ".hpp", ".swift", ".scala", ".sh", ".sql", ".md", ".txt", ".rst",
                 ".toml", ".yaml", ".yml", ".json", ".cfg", ".ini", ".html", ".css"}
MAX_FILE_BYTES = 200_000
WINDOW, STEP = 40, 30  # lines per chunk, lines between chunk starts


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    def __init__(self, model: str = "bge-m3", base_url: str = "http://localhost:11434",
                 allow_remote: bool = False, timeout: int = 120):
        host = urlparse(base_url).hostname or ""
        if host not in ("localhost", "127.0.0.1", "::1") and not allow_remote:
            raise ValueError(f"embedding server {base_url} is not local; set allow_remote = true only if it "
                             "may receive every file in the workspace")
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.name = f"ollama-{model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 32):
            body = json.dumps({"model": self.model, "input": texts[i:i + 32]}).encode()
            req = urllib.request.Request(f"{self.base_url}/api/embed", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out += json.loads(resp.read())["embeddings"]
        return out


@dataclass
class Chunk:
    path: str
    start: int  # 1-based, inclusive
    end: int
    vector: list[float]


def python_chunks(text: str) -> list[tuple[int, int, str]] | None:
    """One chunk per top-level function or class (a long class is split by
    method), so a hit is one definition, not a window of unrelated lines."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    lines = text.splitlines()
    out = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        end = node.end_lineno or node.lineno
        if isinstance(node, ast.ClassDef) and end - start + 1 > 2 * WINDOW:
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    s, e = sub.lineno, sub.end_lineno or sub.lineno
                    out.append((s, e, f"class {node.name}:\n" + "\n".join(lines[s - 1:e][:2 * WINDOW])))
            continue
        out.append((start, end, "\n".join(lines[start - 1:end][:2 * WINDOW])))
    return out or None


def chunks_of(text: str, suffix: str = "") -> list[tuple[int, int, str]]:
    if suffix == ".py":
        chunks = python_chunks(text)
        if chunks:
            return chunks
    lines = text.splitlines()
    out = []
    for s in range(0, max(len(lines), 1), STEP):
        piece = lines[s:s + WINDOW]
        if any(x.strip() for x in piece):
            out.append((s + 1, s + len(piece), "\n".join(piece)))
        if s + WINDOW >= len(lines):
            break
    return out


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class SemanticIndex:
    def __init__(self, workspace: Workspace, embedder: Embedder, index_dir: str = ".harness/index"):
        self.ws = workspace
        self.embedder = embedder
        self.file = workspace.root / index_dir / f"{embedder.name.replace('/', '_').replace(':', '_')}.json"
        self.files: dict[str, dict] = {}  # path -> {"mtime", "size", "chunks": [[start, end, vector]]}
        if self.file.exists():
            try:
                self.files = json.loads(self.file.read_text())
            except ValueError:
                self.files = {}

    def _candidates(self) -> dict[str, Path]:
        out = {}
        for p in self.ws.iter_files(self.ws.root):
            rel = self.ws.rel(p)
            if rel.startswith(".harness/") or p.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if p.stat().st_size <= MAX_FILE_BYTES:
                out[rel] = p
        return out

    def update(self) -> int:
        """Embed new or changed files; drop deleted ones. Returns files embedded."""
        current = self._candidates()
        removed = set(self.files) - set(current)
        for gone in removed:
            del self.files[gone]
        todo = []
        for rel, p in current.items():
            st = p.stat()
            meta = self.files.get(rel)
            if meta and meta["mtime"] == st.st_mtime and meta["size"] == st.st_size:
                continue
            try:
                text = p.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            todo.append((rel, st, chunks_of(text, p.suffix.lower())))
        pieces = [f"{rel}\n{body}" for rel, _, chs in todo for _, _, body in chs]
        vectors = iter(self.embedder.embed(pieces)) if pieces else iter(())
        for rel, st, chs in todo:
            self.files[rel] = {"mtime": st.st_mtime, "size": st.st_size,
                               "chunks": [[s, e, _norm(next(vectors))] for s, e, _ in chs]}
        if todo or removed or not self.file.exists():
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(self.files))
        return len(todo)

    def search(self, query: str, k: int = 5) -> list[tuple[float, Chunk]]:
        self.update()
        q = _norm(self.embedder.embed([query])[0])
        scored = []
        for rel, meta in self.files.items():
            for s, e, v in meta["chunks"]:
                scored.append((sum(a * b for a, b in zip(q, v, strict=False)), Chunk(rel, s, e, v)))
        scored.sort(key=lambda x: -x[0])
        return scored[:k]


class SemanticSearchInput(BaseModel):
    query: str = Field(description="What the code does, in plain words (any language).")
    k: int = Field(5, ge=1, le=20, description="Number of results.")


def semantic_search_tool(index: SemanticIndex, snippet_lines: int = 12) -> Tool:
    def run(args: SemanticSearchInput, ctx: ToolContext) -> ToolOutcome:
        try:
            hits = index.search(args.query, args.k)
        except OSError as exc:
            raise ToolError(f"embedding server unavailable ({exc}); use grep instead")
        if not hits:
            return ToolOutcome("(index is empty)")
        out, level = [], 0
        for score, ch in hits:
            try:
                lines = (index.ws.root / ch.path).read_text().splitlines()[ch.start - 1: ch.end]
            except (OSError, UnicodeDecodeError):
                continue
            snippet = "\n".join(lines[:snippet_lines]) + ("\n..." if len(lines) > snippet_lines else "")
            out.append(f"{ch.path}:{ch.start}-{ch.end} ({score:.2f})\n{snippet}")
            if ctx.path_level:
                level = max(level, ctx.path_level(ch.path))
        return ToolOutcome("\n\n".join(out), level=level)

    return Tool("semantic_search", "Find code or docs by meaning (e.g. 'where do we wait between retries'), "
                "when you do not know the names to grep for. Returns file:line ranges with snippets.",
                SemanticSearchInput, run, wants_context=True)


def from_config(section: dict, workspace: Workspace) -> Tool | None:
    if not section.get("enabled"):
        return None
    unknown = set(section) - {"enabled", "model", "base_url", "allow_remote"}
    if unknown:
        raise ValueError(f"[semantic_search] unknown key(s): {sorted(unknown)}")
    emb = OllamaEmbedder(section.get("model", "bge-m3"), section.get("base_url", "http://localhost:11434"),
                         bool(section.get("allow_remote", False)))
    return semantic_search_tool(SemanticIndex(workspace, emb))

