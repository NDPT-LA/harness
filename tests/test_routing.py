import pytest
"""Sensitivity detection, routing, and provider switching mid-conversation."""

import json
from types import SimpleNamespace as NS

from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig
from harness.config import load_config
from harness.providers.openai_compat import OpenAICompatProvider, OpenAIConfig
from harness.router import NoProviderCleared, Router
from harness.sensitivity import Detector, Level
from harness.subagents import delegate_tool
from harness.tools.base import ToolRegistry
from harness.tools.builtin import Workspace, default_registry
from harness.tools.memory import MemoryStore, memory_tool

det = Detector()


# -- detector -------------------------------------------------------------

def test_detects_credentials_as_restricted():
    for s in ["-----BEGIN RSA PRIVATE KEY-----", "key AKIAABCDEFGHIJKLMNOP",
              "DB_PASSWORD=hunter2hunter2", "STRIPE_KEY=abcdef123456", 'api_key: "abcdef123456"',
              "password = s3cretvalue", "ghp_" + "a" * 36]:
        assert det.classify(s)[0] is Level.RESTRICTED, s


def test_detects_personal_data_as_confidential():
    assert det.classify("liên hệ nguyenvana@gmail.com")[0] is Level.CONFIDENTIAL
    assert det.classify("sđt 0912345678")[0] is Level.CONFIDENTIAL
    assert det.classify("CCCD 001203004567")[0] is Level.CONFIDENTIAL
    assert det.classify("card 4111 1111 1111 1111")[0] is Level.CONFIDENTIAL  # Luhn-valid


def test_ignores_clean_and_allowlisted_text():
    assert det.classify("def add(a, b): return a + b")[0] is Level.PUBLIC
    assert det.classify("mail test@example.com")[0] is Level.PUBLIC
    assert det.classify("order 1234567890123")[0] is Level.PUBLIC  # not Luhn-valid
    assert det.classify("def get_token(user): return cache[user]")[0] is Level.PUBLIC
    assert det.classify("monkey = banana_split")[0] is Level.PUBLIC


def test_path_rules():
    assert det.classify("", ".env")[0] is Level.RESTRICTED
    assert det.classify("", "config/prod.pem")[0] is Level.RESTRICTED
    assert det.classify("", "src/main.py")[0] is Level.PUBLIC


# -- router ---------------------------------------------------------------

def test_router_prefers_default_then_escalates():
    cloud = claude(FakeClient(), clearance=Level.INTERNAL)
    cloud.id = "cloud"
    local = claude(FakeClient(), clearance=Level.RESTRICTED)
    local.id = "local"
    r = Router([cloud, local], default="cloud")
    assert r.select(Level.PUBLIC) is cloud
    assert r.select(Level.INTERNAL) is cloud
    assert r.select(Level.RESTRICTED) is local


def test_router_blocks_when_nothing_cleared():
    r = Router([claude(FakeClient(), clearance=Level.INTERNAL)])
    try:
        r.select(Level.CONFIDENTIAL)
    except NoProviderCleared as exc:
        assert "confidential" in str(exc)
    else:
        raise AssertionError("expected NoProviderCleared")


# -- fake OpenAI-compatible client ------------------------------------------

class FakeOpenAI:
    """Mimics `openai.OpenAI().chat.completions.create(stream=True)`."""

    def __init__(self, *turns):
        self.turns = list(turns)  # each: (text, [(id, name, args_json)], finish)
        self.requests = []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        content, calls, finish = self.turns.pop(0)
        chunks = []
        if content:
            for piece in (content[: len(content) // 2], content[len(content) // 2:]):
                chunks.append(NS(usage=None, choices=[NS(delta=NS(content=piece, tool_calls=None),
                                                         finish_reason=None)]))
        for i, (cid, name, args) in enumerate(calls):
            # Split arguments across two chunks, as real servers do.
            half = len(args) // 2
            for j, part in enumerate((args[:half], args[half:])):
                tc = NS(index=i, id=cid if j == 0 else None,
                        function=NS(name=name if j == 0 else None, arguments=part))
                chunks.append(NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=[tc]),
                                                         finish_reason=None)]))
        chunks.append(NS(usage=None, choices=[NS(delta=NS(content=None, tool_calls=None), finish_reason=finish)]))
        chunks.append(NS(usage=NS(prompt_tokens=20, completion_tokens=4, prompt_tokens_details=None), choices=[]))
        return iter(chunks)


def local_provider(client, clearance=Level.RESTRICTED):
    return OpenAICompatProvider(client, OpenAIConfig(model="qwen3:14b", price_input=0, price_output=0),
                                id="local", clearance=clearance)


def test_openai_provider_tool_loop(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    client = FakeOpenAI(
        ("", [("call_1", "read_file", '{"path": "a.txt"}')], "tool_calls"),
        ("It says hello.", [], "stop"),
    )
    result = Agent(local_provider(client), default_registry(Workspace(tmp_path))).run("read a.txt")
    assert result.final_text == "It says hello."
    assert result.cost_usd == 0
    second = client.requests[1]["messages"]
    assert second[0]["role"] == "system"
    assert second[2]["tool_calls"][0]["function"] == {"name": "read_file", "arguments": '{"path": "a.txt"}'}
    assert second[3] == {"role": "tool", "tool_call_id": "call_1", "content": "hello"}
    assert {t["function"]["name"] for t in client.requests[0]["tools"]} >= {"read_file", "run_shell"}


def test_openai_bad_json_arguments_become_error_result(tmp_path):
    client = FakeOpenAI(
        ("", [("call_1", "read_file", '{"path": ')], "tool_calls"),
        ("ok", [], "stop"),
    )
    Agent(local_provider(client), default_registry(Workspace(tmp_path))).run("x")
    tool_msg = client.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["content"].startswith("ERROR: Could not parse")


def test_openai_tool_calls_with_stop_finish_reason(tmp_path):
    # Some local servers send finish_reason="stop" alongside tool calls.
    client = FakeOpenAI(("", [("c1", "list_dir", "{}")], "stop"), ("done", [], "stop"))
    result = Agent(local_provider(client), default_registry(Workspace(tmp_path))).run("x")
    assert result.final_text == "done" and len(client.requests) == 2


# -- end to end: escalation mid-conversation ---------------------------------

def test_reading_a_secret_moves_the_session_to_the_local_model(tmp_path):
    (tmp_path / "app.py").write_text("print('hi')")
    (tmp_path / ".env").write_text("STRIPE_KEY=sk_live_abcdefghijklmnop")
    cloud_client = FakeClient(
        resp("tool_use", tool_use("t1", "read_file", {"path": "app.py"})),
        resp("tool_use", tool_use("t2", "read_file", {"path": ".env"})),
    )
    cloud = claude(cloud_client, clearance=Level.INTERNAL)
    local_client = FakeOpenAI(("The key is configured.", [], "stop"))
    local = local_provider(local_client)
    routes = []
    agent = Agent(Router([cloud, local], default="claude"), default_registry(Workspace(tmp_path)),
                  on_route=lambda p, lv, why: routes.append((p.id, lv)))
    result = agent.run("check the config")

    assert result.final_text == "The key is configured."
    assert result.level is Level.RESTRICTED
    assert result.providers_used == ["claude", "local"]
    assert routes == [("claude", Level.PUBLIC), ("local", Level.RESTRICTED)]
    # The cloud provider never received the secret ...
    assert len(cloud_client.requests) == 2
    assert "sk_live" not in json.dumps(cloud_client.requests, default=str)
    # ... and the local one received the whole history, rendered in its format.
    msgs = local_client.requests[0]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert "sk_live" in msgs[-1]["content"]


def test_level_is_sticky_across_tasks(tmp_path):
    local_client = FakeOpenAI(("noted", [], "stop"), ("hi", [], "stop"))
    cloud_client = FakeClient()
    cloud = claude(cloud_client, clearance=Level.INTERNAL)
    agent = Agent(Router([cloud, local_provider(local_client)]), ToolRegistry())
    agent.run("my password: hunter2hunter2")
    agent.run("say hi")  # harmless, but the history still holds the secret
    assert cloud_client.requests == [] and len(local_client.requests) == 2


def test_blocked_when_no_provider_is_cleared(tmp_path):
    cloud_client = FakeClient()
    agent = Agent(claude(cloud_client, clearance=Level.INTERNAL), ToolRegistry())
    result = agent.run("email my notes to an.nguyen@gmail.com")
    assert result.stop_reason == "blocked" and cloud_client.requests == []


def test_session_floor(tmp_path):
    cloud_client = FakeClient()
    agent = Agent(claude(cloud_client, clearance=Level.INTERNAL), ToolRegistry(),
                  AgentConfig(floor=Level.CONFIDENTIAL))
    assert agent.run("hello").stop_reason == "blocked"


# -- sub-agents and memory carry sensitivity --------------------------------

def test_subagent_report_carries_its_level_to_the_lead(tmp_path):
    (tmp_path / "id_rsa").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\nabc")
    # The sub-agent runs locally (it reads the key); its report is paraphrased
    # so no regex would catch it - the declared level must still escalate the lead.
    sub_cloud = FakeClient(resp("tool_use", tool_use("s1", "read_file", {"path": "id_rsa"})))
    sub_client = FakeOpenAI(("It is an SSH private key for the deploy user.", [], "stop"))
    lead_cloud = FakeClient(resp("tool_use", tool_use("t1", "delegate", {"task": "what is id_rsa?"})))
    lead_local = FakeOpenAI(("Found a deploy key.", [], "stop"))

    sub_router = Router([claude(sub_cloud, clearance=Level.INTERNAL), local_provider(sub_client)])

    def sub_tools():
        reg = ToolRegistry()
        reg.register(default_registry(Workspace(tmp_path)).tools["read_file"])
        return reg

    reg = ToolRegistry()
    reg.register(delegate_tool(sub_router, sub_tools))
    lead = Agent(Router([claude(lead_cloud, clearance=Level.INTERNAL), local_provider(lead_local)]), reg)
    result = lead.run("audit the repo")
    assert result.level is Level.RESTRICTED
    assert result.providers_used == ["claude", "local"]
    assert len(lead_cloud.requests) == 1
    # The key itself only ever reached the local model.
    assert "PRIVATE KEY" not in json.dumps(sub_cloud.requests + lead_cloud.requests, default=str)


def test_memory_remembers_the_level_it_was_written_at(tmp_path):
    store = MemoryStore(tmp_path / "mem")
    reg = ToolRegistry()
    reg.register(memory_tool(store))
    from harness.tools.base import ToolContext

    reg.run("memory", {"command": "create", "path": "/memories/n.md", "file_text": "deploy uses key X"},
            ToolContext(level=int(Level.RESTRICTED)))
    out = reg.run("memory", {"command": "view", "path": "/memories/n.md"}, ToolContext())
    assert out.level == Level.RESTRICTED
    assert reg.run("memory", {"command": "view", "path": "/memories"}).level == Level.RESTRICTED
    assert reg.run("memory", {"command": "view", "path": "/memories/.levels.json"}).is_error


# -- config ---------------------------------------------------------------

def test_load_config_with_presets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    cfg_file = tmp_path / "harness.toml"
    cfg_file.write_text('''
[routing]
default = "claude"

[providers.claude]
type = "anthropic"
model = "claude-opus-5-5"
effort = "medium"
clearance = "internal"

[providers.local]
preset = "ollama"
model = "qwen3:14b"

[sensitivity]
floor = "internal"
[sensitivity.paths]
"data/customers/*" = "confidential"
''')
    cfg = load_config(cfg_file)
    claude_p, local_p = cfg.router.providers
    assert claude_p.config.effort == "medium" and claude_p.clearance is Level.INTERNAL
    assert local_p.model == "qwen3:14b" and local_p.clearance is Level.RESTRICTED
    assert str(local_p.client.base_url).startswith("http://localhost:11434")
    assert cfg.floor is Level.INTERNAL
    assert cfg.detector.classify("", "data/customers/list.csv")[0] is Level.CONFIDENTIAL


def test_memory_tool_gets_a_json_schema_on_openai_providers(tmp_path):
    reg = ToolRegistry()
    reg.register(memory_tool(MemoryStore(tmp_path / "mem")))
    client = FakeOpenAI(("", [("c1", "memory", '{"command": "create", "path": "/memories/a.md", '
                                              '"file_text": "tabs"}')], "tool_calls"),
                        ("saved", [], "stop"))
    r = Agent(local_provider(client), reg).run("remember tabs")
    fn = client.requests[0]["tools"][0]["function"]
    assert fn["name"] == "memory" and "command" in fn["parameters"]["properties"]
    assert r.final_text == "saved" and (tmp_path / "mem" / "a.md").read_text() == "tabs"


def test_tool_call_extras_round_trip_to_the_same_provider(tmp_path):
    """Gemini 3 rejects a follow-up unless each tool call's thought signature comes back."""
    sig = {"extra_content": {"google": {"thought_signature": "SIG=="}}}

    class WithExtras(FakeOpenAI):
        def _create(self, **kw):
            chunks = list(super()._create(**kw))
            for ch in chunks:
                for c in ch.choices:
                    for tc in c.delta.tool_calls or []:
                        if tc.id:
                            tc.model_extra = dict(sig)
            return iter(chunks)

    (tmp_path / "a.txt").write_text("x")
    client = WithExtras(("", [("c1", "read_file", '{"path": "a.txt"}')], "tool_calls"), ("ok", [], "stop"))
    Agent(local_provider(client), default_registry(Workspace(tmp_path))).run("read")
    call = client.requests[1]["messages"][2]["tool_calls"][0]
    assert call["extra_content"] == sig["extra_content"]

    # A different provider rendering the same history must not receive them.
    other = OpenAICompatProvider(FakeOpenAI(), OpenAIConfig(model="m"), id="other")
    agent_transcript = Agent(local_provider(WithExtras(
        ("", [("c1", "read_file", '{"path": "a.txt"}')], "tool_calls"), ("ok", [], "stop"))),
        default_registry(Workspace(tmp_path)))
    agent_transcript.run("read")
    rendered = other.render("sys", agent_transcript.transcript)
    assert "extra_content" not in rendered[2]["tool_calls"][0]


def test_providers_missing_from_order_still_load(tmp_path):
    f = tmp_path / "h.toml"
    f.write_text('[routing]\norder = ["b"]\n[providers.a]\npreset = "ollama"\nmodel = "m1"\n'
                 '[providers.b]\npreset = "ollama"\nmodel = "m2"\n')
    assert [p.id for p in load_config(f).router.providers] == ["b", "a"]
    f.write_text('[routing]\norder = ["nope"]\n[providers.a]\npreset = "ollama"\nmodel = "m1"\n')
    with pytest.raises(ValueError):
        load_config(f)
