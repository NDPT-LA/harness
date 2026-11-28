"""Live tests against a real Ollama model. Skipped unless HARNESS_LIVE_MODEL is set:

    HARNESS_LIVE_MODEL=qwen3:4b uv run pytest tests/live -v

Small models are not deterministic; these check the harness end to end, not
model quality, so prompts are kept simple and explicit.
"""

import os
from pathlib import Path

import pytest

from harness import Agent, Level, Router
from harness.providers import OpenAICompatProvider, OpenAIConfig
from harness.tools.builtin import Workspace, default_registry

MODEL = os.environ.get("HARNESS_LIVE_MODEL")
BASE_URL = os.environ.get("HARNESS_LIVE_BASE_URL", "http://localhost:11434/v1")
pytestmark = pytest.mark.skipif(not MODEL, reason="set HARNESS_LIVE_MODEL to run live tests")


def provider(pid="local", clearance=Level.RESTRICTED):
    import openai

    client = openai.OpenAI(base_url=BASE_URL, api_key=os.environ.get("HARNESS_LIVE_API_KEY", "ollama"))
    cfg = OpenAIConfig(model=MODEL, max_tokens=16384, price_input=0, price_output=0,
                       reasoning_effort=os.environ.get("HARNESS_LIVE_EFFORT", "low"))
    return OpenAICompatProvider(client, cfg, id=pid, clearance=clearance)


def test_reads_a_file(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("The secret word is PINEAPPLE.\n")
    r = Agent(provider(), default_registry(Workspace(tmp_path))).run(
        "Read notes.txt and tell me the secret word. Answer with just the word.")
    assert r.stop_reason == "end_turn"
    assert "PINEAPPLE" in r.final_text.upper()


def test_writes_and_runs_code(tmp_path: Path):
    r = Agent(provider(), default_registry(Workspace(tmp_path))).run(
        "Create a file add.py that defines add(a, b) returning a + b and at the bottom prints add(2, 3). "
        "Then run it with `python3 add.py` using run_shell and tell me the output.")
    assert (tmp_path / "add.py").exists()
    assert "5" in r.final_text


def test_secret_moves_session_to_cleared_provider(tmp_path: Path):
    (tmp_path / "app.py").write_text("import os\nKEY = os.environ['STRIPE_KEY']\n")
    (tmp_path / ".env").write_text("STRIPE_KEY=sk_live_abcdefghijklmnop1234\n")
    routes = []
    router = Router([provider("cloud", Level.INTERNAL), provider("local", Level.RESTRICTED)], default="cloud")
    r = Agent(router, default_registry(Workspace(tmp_path)),
              on_route=lambda p, lv, why: routes.append(p.id)).run(
        "Read app.py, then read .env, and tell me which environment variable app.py needs "
        "and whether .env sets it.")
    assert routes == ["cloud", "local"]
    assert r.level is Level.RESTRICTED
    assert "STRIPE_KEY" in r.final_text
