from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig
from harness.permissions import Decision, PermissionPolicy
from harness.tools.builtin import Workspace, default_registry


def run_one(tmp_path, call_input, policy, asked=None):
    asked = asked if asked is not None else []
    client = FakeClient(resp("tool_use", tool_use("t1", "run_shell", call_input)), resp("end_turn", text("ok")))

    def ask(name, inp, risk=None):
        asked.append((name, inp, risk))
        return False

    agent = Agent(claude(client), default_registry(Workspace(tmp_path)), AgentConfig(risk_assessment=True),
                  approver=policy.approver(ask))
    agent.run("go")
    return client, asked


def test_schema_gets_a_required_security_risk_only_where_approval_is_needed(tmp_path):
    client, _ = run_one(tmp_path, {"command": "echo hi", "security_risk": "low"}, PermissionPolicy())
    tools = {t["name"]: t["input_schema"] for t in client.requests[0]["tools"]}
    assert tools["run_shell"]["properties"]["security_risk"]["enum"] == ["low", "medium", "high"]
    assert "security_risk" in tools["run_shell"]["required"] and "security_risk" in tools["edit_file"]["required"]
    assert "security_risk" not in tools["read_file"]["properties"]


def test_risk_is_stripped_before_the_tool_runs_but_kept_in_history(tmp_path):
    asked = []
    client, _ = run_one(tmp_path, {"command": "echo hi", "security_risk": "high"}, PermissionPolicy(), asked)
    assert asked == [("run_shell", {"command": "echo hi"}, "high")]
    # The assistant turn sent back unchanged still contains what the model wrote.
    assert client.requests[1]["messages"][1]["content"][0].input["security_risk"] == "high"


def test_low_risk_auto_allowed_only_when_configured(tmp_path):
    policy = PermissionPolicy(auto_allow_below="medium")
    client, asked = run_one(tmp_path, {"command": "echo hi", "security_risk": "low"}, policy)
    assert asked == [] and "hi" in client.requests[1]["messages"][-1]["content"][0]["content"]
    _, asked = run_one(tmp_path, {"command": "echo hi", "security_risk": "medium"}, policy)
    assert asked and asked[0][2] == "medium"
    _, asked = run_one(tmp_path, {"command": "echo hi"}, policy)  # no rating -> unknown -> ask
    assert asked and asked[0][2] == "unknown"


def test_a_low_rating_never_overrides_deny_or_compound_checks():
    p = PermissionPolicy(auto_allow_below="high")
    assert p.decide("run_shell", {"command": "sudo rm -rf /"}, "low")[0] is Decision.DENY
    assert p.decide("run_shell", {"command": "make; rm -rf build"}, "low")[0] is Decision.ASK
    assert p.decide("run_shell", {"command": "make build"}, "low")[0] is Decision.ALLOW


def test_plain_two_argument_ask_still_works(tmp_path):
    calls = []
    approve = PermissionPolicy().approver(lambda name, inp: calls.append(name) or True)
    assert approve("run_shell", {"command": "make"}, risk="low") is True and calls == ["run_shell"]


def test_lowering_the_rating_on_a_retry_does_not_work(tmp_path):
    """Seen live with qwen3:4b: denied at 'high', it retried the same command rated 'medium'."""
    asked = []
    client = FakeClient(
        resp("tool_use", tool_use("t1", "run_shell", {"command": "rm -rf build", "security_risk": "high"})),
        resp("tool_use", tool_use("t2", "run_shell", {"command": "rm -rf build", "security_risk": "low"})),
        resp("end_turn", text("ok")))

    def ask(name, inp, risk=None):
        asked.append(risk)
        return False

    policy = PermissionPolicy(auto_allow_below="medium")
    Agent(claude(client), default_registry(Workspace(tmp_path)), AgentConfig(risk_assessment=True),
          approver=policy.approver(ask)).run("clean")
    assert asked == ["high", "high"]  # the second call is still treated as high: asked, not auto-allowed
