"""Redaction (masking for less-cleared providers) and cost/quality routing."""

import json

from test_routing import FakeOpenAI

from harness.agent import Agent, AgentConfig
from harness.config import load_config
from harness.providers.openai_compat import OpenAICompatProvider, OpenAIConfig
from harness.redaction import RedactingProvider, Redactor
from harness.router import Router
from harness.sensitivity import Detector, Level
from harness.sessions import SessionStore
from harness.tools.base import Tool, ToolOutcome, ToolRegistry
from harness.tools.builtin import ReadFileInput, Workspace, default_registry


def oa(client, pid, clearance, price=None, quality=None, redact=False, redactor=None):
    cfg = OpenAIConfig(model=pid, price_input=price, price_output=None if price is None else price * 5)
    p = OpenAICompatProvider(client, cfg, id=pid, clearance=clearance)
    p.quality = quality
    return RedactingProvider(p, redactor or Redactor()) if redact else p


# -- redactor ---------------------------------------------------------------------

def test_redactor_masks_consistently_and_rehydrates():
    r = Redactor()
    s = "Mail an.nguyen@gmail.com or call 0912345678. Again: an.nguyen@gmail.com. DB_PASSWORD=hunter2hunter2"
    out = r.redact(s, Level.INTERNAL)
    assert out == "Mail <EMAIL_1> or call <VN_PHONE_1>. Again: <EMAIL_1>. DB_PASSWORD=<SECRET_ASSIGNMENT_1>"
    assert r.rehydrate(out) == s
    assert r.redact("contact an.nguyen@gmail.com", Level.INTERNAL) == "contact <EMAIL_1>"  # stable across calls
    assert r.redact(s, Level.CONFIDENTIAL).count("<EMAIL") == 0  # personal data allowed at confidential
    key = "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAAB3Nza\n-----END OPENSSH PRIVATE KEY-----\nafter"
    assert r.redact(key, Level.INTERNAL) == "<PRIVATE_KEY_1>\nafter"
    assert r.rehydrate("<EMAIL_9> unknown stays") == "<EMAIL_9> unknown stays"


# -- redacting provider end to end ------------------------------------------------

def test_cloud_gets_masked_data_and_tools_get_real_values(tmp_path):
    (tmp_path / "customers.txt").write_text("An Nguyen, an.nguyen@gmail.com, 0912345678\n")
    cloud_client = FakeOpenAI(
        ("", [("c1", "read_file", '{"path": "customers.txt"}')], "tool_calls"),
        ("", [("c2", "write_file", '{"path": "contacts.md", "content": "- <EMAIL_1> (<VN_PHONE_1>)"}')], "tool_calls"),
        ("Saved <EMAIL_1>.", [], "stop"),
    )
    cloud = oa(cloud_client, "cloud", Level.INTERNAL, redact=True)
    agent = Agent(Router([cloud]), default_registry(Workspace(tmp_path)))
    result = agent.run("Put the contacts from customers.txt into contacts.md")

    sent = json.dumps(cloud_client.requests)
    assert "an.nguyen@gmail.com" not in sent and "0912345678" not in sent
    assert "<EMAIL_1>" in sent and "<VN_PHONE_1>" in sent
    # Tools ran with the real values; the user sees the real value.
    assert (tmp_path / "contacts.md").read_text() == "- an.nguyen@gmail.com (0912345678)"
    assert result.final_text == "Saved an.nguyen@gmail.com." and result.level is Level.CONFIDENTIAL
    assert result.stop_reason == "end_turn"


def test_path_based_sensitivity_cannot_be_masked(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "people.csv").write_text("name,city\nTran Thi B,Da Nang\n")  # nothing detectable
    det = Detector()
    det.path_rules["data/*"] = Level.CONFIDENTIAL
    cloud_client = FakeOpenAI(("", [("c1", "read_file", '{"path": "data/people.csv"}')], "tool_calls"))
    local_client = FakeOpenAI(("2 rows", [], "stop"))
    router = Router([oa(cloud_client, "cloud", Level.INTERNAL, redact=True),
                     oa(local_client, "local", Level.RESTRICTED)])
    result = Agent(router, default_registry(Workspace(tmp_path)), detector=det).run("summarize data/people.csv")
    assert result.providers_used == ["cloud", "local"]
    assert "Tran Thi B" not in json.dumps(cloud_client.requests)


def test_declared_levels_cannot_be_masked(tmp_path):
    reg = ToolRegistry()
    reg.register(Tool("crm", "CRM lookup", ReadFileInput, lambda a: ToolOutcome("VIP since 2019", level=2)))
    cloud_client = FakeOpenAI(("", [("c1", "crm", '{"path": "x"}')], "tool_calls"))
    result = Agent(Router([oa(cloud_client, "cloud", Level.INTERNAL, redact=True)]), reg).run("check")
    assert result.stop_reason == "blocked"


def test_residual_level_survives_resume(tmp_path):
    store = SessionStore(tmp_path / "s")
    w = store.create()
    a = Agent(Router([oa(FakeOpenAI(("ok", [], "stop")), "local", Level.RESTRICTED)]), ToolRegistry(), session=w)
    a.run("email me at an.nguyen@gmail.com")
    data = store.load(w.id)
    assert data.level is Level.CONFIDENTIAL and data.residual is Level.PUBLIC
    cloud_client = FakeOpenAI(("hi", [], "stop"))
    b = Agent(Router([oa(cloud_client, "cloud", Level.INTERNAL, redact=True)]), ToolRegistry())
    b.restore(data)
    assert b.run("continue").stop_reason == "end_turn"
    assert "an.nguyen@gmail.com" not in json.dumps(cloud_client.requests)


# -- cost / quality routing --------------------------------------------------------

def test_cost_strategy_picks_cheapest_good_enough():
    big = oa(FakeOpenAI(), "big", Level.INTERNAL, price=4.0, quality=0.9)
    mid = oa(FakeOpenAI(), "mid", Level.INTERNAL, price=0.5, quality=0.7)
    local = oa(FakeOpenAI(), "local", Level.RESTRICTED, price=0.0, quality=0.4)
    mystery = oa(FakeOpenAI(), "mystery", Level.INTERNAL, price=None, quality=0.95)
    r = Router([big, mid, local, mystery], strategy="cost")
    assert r.select(Level.PUBLIC, min_quality=0.0).id == "local"
    assert r.select(Level.PUBLIC, min_quality=0.6).id == "mid"
    assert r.select(Level.PUBLIC, min_quality=0.85).id == "big"  # unknown price sorts after known
    assert r.select(Level.PUBLIC, min_quality=0.99).id == "mystery"  # nothing good enough: best quality
    assert r.select(Level.RESTRICTED, min_quality=0.9).id == "local"  # clearance always comes first


def test_escalates_after_repeated_tool_errors(tmp_path):
    weak_client = FakeOpenAI(*[("", [(f"c{i}", "read_file", '{"path": "missing.txt"}')], "tool_calls") for i in range(3)])
    strong_client = FakeOpenAI(("The file does not exist.", [], "stop"))
    weak = oa(weak_client, "weak", Level.RESTRICTED, price=0.0, quality=0.5)
    strong = oa(strong_client, "strong", Level.RESTRICTED, price=3.0, quality=0.9)
    routes = []
    agent = Agent(Router([weak, strong], strategy="cost"), default_registry(Workspace(tmp_path)),
                  AgentConfig(escalate_after_errors=3), on_route=lambda p, lv, why: routes.append((p.id, why)))
    result = agent.run("read missing.txt")
    assert result.providers_used == ["weak", "strong"] and result.final_text == "The file does not exist."
    assert routes[1][1].startswith("escalated:")  # 3 errors, or the same failing call 3 times
    assert len(weak_client.requests) == 3


def test_config_wires_redaction_and_cost_routing(tmp_path, monkeypatch):
    f = tmp_path / "h.toml"
    f.write_text('''
[routing]
strategy = "cost"
min_quality = 0.6
[providers.cloud]
preset = "ollama"
model = "big"
clearance = "internal"
redact = true
quality = 0.8
price_input = 1.0
price_output = 5.0
[providers.local]
preset = "ollama"
model = "small"
clearance = "restricted"
quality = 0.5
''')
    cfg = load_config(f)
    cloud, _local = cfg.router.providers
    assert isinstance(cloud, RedactingProvider) and cloud.quality == 0.8 and cloud.id == "cloud"
    assert cloud.redactor.detector is cfg.detector
    assert cfg.router.strategy == "cost" and cfg.router.select(Level.CONFIDENTIAL, Level.PUBLIC).id == "cloud"


def test_restricted_is_not_masked_by_default(tmp_path):
    cloud_client = FakeOpenAI(("ok", [], "stop"))
    blocked = Agent(Router([oa(cloud_client, "cloud", Level.INTERNAL, redact=True)]), ToolRegistry()).run(
        "the db password is DB_PASSWORD=hunter2hunter2")
    assert blocked.stop_reason == "blocked" and cloud_client.requests == []
    opted = RedactingProvider(oa(FakeOpenAI(("ok", [], "stop")), "cloud", Level.INTERNAL), Redactor(),
                              max_level=Level.RESTRICTED)
    assert Agent(Router([opted]), ToolRegistry()).run("DB_PASSWORD=hunter2hunter2").stop_reason == "end_turn"
    assert "hunter2" not in json.dumps(opted.inner.client.requests)


def test_shell_commands_do_not_inherit_secrets(tmp_path, monkeypatch):
    from harness.tools.builtin import scrubbed_env

    env = scrubbed_env({"PATH": "/bin", "HOME": "/h", "GEMINI_API_KEY": "x", "GITHUB_TOKEN": "y",
                        "DATABASE_URL": "postgres://u:p@h/db", "AWS_SECRET_ACCESS_KEY": "z", "EDITOR": "vim"})
    assert env == {"PATH": "/bin", "HOME": "/h", "EDITOR": "vim"}
    monkeypatch.setenv("MY_SERVICE_API_KEY", "s3cr3t-value")
    out = default_registry(Workspace(tmp_path)).run("run_shell", {"command": "env"})
    assert "s3cr3t-value" not in out.content and "PATH=" in out.content


def test_stream_rehydrator_handles_split_placeholders():
    from harness.redaction import Redactor, StreamRehydrator

    r = Redactor()
    masked = r.redact("mail an.nguyen@gmail.com now", Level.PUBLIC)
    assert "<EMAIL_1>" in masked
    s = StreamRehydrator(r)
    chunks = ["mail <EM", "AIL_", "1> now", " a < b"]
    out = "".join(s.feed(c) for c in chunks) + s.flush()
    assert out == "mail an.nguyen@gmail.com now a < b"
