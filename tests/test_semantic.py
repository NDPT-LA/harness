import json
import os
import re
import shutil
import urllib.request
from pathlib import Path

import pytest

from harness.semantic import OllamaEmbedder, SemanticIndex, chunks_of, semantic_search_tool
from harness.tools.base import ToolContext
from harness.tools.builtin import Workspace

TASK = Path(__file__).parent.parent / "evals" / "staging" / "find-by-meaning" / "workspace"
if not TASK.exists():
    TASK = Path(__file__).parent.parent / "evals" / "tasks" / "find-by-meaning" / "workspace"

# A toy embedder: words map to "concepts", so synonyms land close together.
CONCEPTS = [{"wait", "idle", "sleep", "pause", "gap"}, {"retry", "retrying", "attempt", "again", "failed"},
            {"deadline", "timeout", "monotonic"}, {"fetch", "request", "network"}]


class ToyEmbedder:
    name = "toy"

    def __init__(self):
        self.calls = 0

    def embed(self, texts):
        self.calls += len(texts)
        out = []
        for t in texts:
            words = re.findall(r"[a-z]+", t.lower())
            out.append([sum(w in c for w in words) + 0.01 for c in CONCEPTS])
        return out


def test_python_is_chunked_by_definition():
    from harness.semantic import chunks_of

    chs = chunks_of("import x\n\n@dec\ndef a():\n    pass\n\nclass B:\n    y = 1\n", ".py")
    assert [(s, e) for s, e, _ in chs] == [(3, 5), (7, 8)]


def test_chunks_overlap_and_cover():
    text = "\n".join(f"l{i}" for i in range(100))
    chs = chunks_of(text)
    assert chs[0][:2] == (1, 40) and chs[1][0] == 31 and chs[-1][1] == 100


def test_finds_by_meaning_and_updates_incrementally(tmp_path):
    shutil.copytree(TASK, tmp_path / "ws")
    ws = Workspace(tmp_path / "ws")
    emb = ToyEmbedder()
    idx = SemanticIndex(ws, emb)
    hits = idx.search("how long to sit idle before another attempt")
    assert hits[0][1].path == "svc/pacing.py"
    before = emb.calls
    idx.search("again")
    assert emb.calls == before + 1  # only the query: nothing re-embedded
    (tmp_path / "ws" / "svc" / "clock.py").unlink()
    idx.update()
    assert "svc/clock.py" not in idx.files
    reloaded = SemanticIndex(ws, emb)  # persisted on disk, vectors only
    assert set(reloaded.files) == set(idx.files)
    assert "sleep" not in (tmp_path / "ws" / ".harness" / "index" / "toy.json").read_text()


def test_tool_declares_path_level(tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "notes.md").write_text("wait idle pause before retry attempt")
    tool = semantic_search_tool(SemanticIndex(Workspace(tmp_path), ToyEmbedder()))
    out = tool.fn(type("A", (), {"query": "wait before retry", "k": 1})(), ToolContext(path_level=lambda p: 3))
    assert "secrets/notes.md:1-1" in out.content and out.level == 3


def test_remote_embedding_server_needs_opt_in():
    with pytest.raises(ValueError):
        OllamaEmbedder(base_url="https://embeddings.example.com")
    OllamaEmbedder(base_url="https://embeddings.example.com", allow_remote=True)


def _ollama_has(model):
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            return any(m["name"].startswith(model) for m in json.loads(r.read())["models"])
    except OSError:
        return False


@pytest.mark.skipif(not os.environ.get("HARNESS_LIVE") or not _ollama_has("bge-m3"),
                    reason="live: set HARNESS_LIVE=1 with Ollama and bge-m3")
def test_live_bge_m3(tmp_path):
    shutil.copytree(TASK, tmp_path / "ws")
    idx = SemanticIndex(Workspace(tmp_path / "ws"), OllamaEmbedder("bge-m3"))
    # Measured: generic embeddings rank code loosely (the English query puts
    # pacing.py 4th of 4, the Vietnamese one 1st); a hit list, not an oracle.
    hits = idx.search("which function decides how long to wait before retrying a failed request", k=4)
    assert "svc/pacing.py" in [c.path for _, c in hits]
    assert idx.search("hàm nào quyết định chờ bao lâu trước khi thử lại")[0][1].path == "svc/pacing.py"
