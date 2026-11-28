from test_routing import FakeOpenAI

from harness.agent import Agent
from harness.providers.openai_compat import OpenAICompatProvider, OpenAIConfig
from harness.sensitivity import Level
from harness.text_tools import parse_tool_calls
from harness.tools.builtin import Workspace, default_registry


def text_provider(client):
    return OpenAICompatProvider(client, OpenAIConfig(model="gemma3:4b", tool_calling="text", price_input=0,
                                                     price_output=0), id="local", clearance=Level.RESTRICTED)


def test_parse_variants():
    text, calls = parse_tool_calls('Let me look.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n'
                                   '</tool_call>\n<tool_call>```json\n{"name": "list_dir", "arguments": "{}"}\n```'
                                   '</tool_call>\n<tool_result>made up</tool_result>')
    assert text == "Let me look."
    assert [(c.name, c.input) for c in calls] == [("read_file", {"path": "a"}), ("list_dir", {})]
    assert all(c.parse_error is None for c in calls)
    _, bad = parse_tool_calls("<tool_call>{name: read_file}</tool_call>")
    assert bad[0].parse_error
    _, unterminated = parse_tool_calls('<tool_call>\n{"name": "list_dir", "arguments": {}}')  # cut by a stop sequence
    assert unterminated[0].name == "list_dir"
    assert parse_tool_calls("All done, no tools needed.") == ("All done, no tools needed.", [])


def test_text_mode_loop(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    client = FakeOpenAI(
        ('I will read it.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>', [], "stop"),
        ("It says hello.", [], "stop"),
    )
    result = Agent(text_provider(client), default_registry(Workspace(tmp_path))).run("read a.txt")
    assert result.final_text == "It says hello."
    first, second = client.requests
    assert "tools" not in first and first["stop"] == ["<tool_result"]
    assert "<tool_call>" in first["messages"][0]["content"] and '"name": "read_file"' in first["messages"][0]["content"]
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert second["messages"][2]["content"].startswith("I will read it.\n<tool_call>")
    assert second["messages"][3]["content"] == "<tool_result>\nhello\n</tool_result>"


def test_text_mode_format_errors_go_back_to_the_model(tmp_path):
    client = FakeOpenAI(("<tool_call>read_file a.txt</tool_call>", [], "stop"), ("sorry", [], "stop"))
    Agent(text_provider(client), default_registry(Workspace(tmp_path))).run("x")
    feedback = client.requests[1]["messages"][-1]["content"]
    assert 'status="error"' in feedback and "Could not parse tool arguments" in feedback


def json_provider(client):
    return OpenAICompatProvider(client, OpenAIConfig(model="qwen3:1.7b", tool_calling="json", price_input=0,
                                                     price_output=0), id="local", clearance=Level.RESTRICTED)


def test_json_mode_loop(tmp_path):
    from harness.text_tools import action_schema

    (tmp_path / "a.txt").write_text("hello")
    client = FakeOpenAI(
        ('{"tool": "read_file", "input": {"path": "a.txt"}}', [], "stop"),
        ('{"final": "It says hello."}', [], "stop"),
    )
    tools = default_registry(Workspace(tmp_path))
    result = Agent(json_provider(client), tools).run("read a.txt")
    assert result.final_text == "It says hello."
    first, second = client.requests
    fmt = first["response_format"]
    assert fmt["type"] == "json_schema" and "tools" not in first
    names = {o["properties"]["tool"]["enum"][0] for o in fmt["json_schema"]["schema"]["anyOf"] if "tool" in o["properties"]}
    assert {"read_file", "write_file", "run_shell"} <= names
    assert "Tool result:\nhello" in second["messages"][-1]["content"]
    assert second["messages"][2] == {"role": "assistant",
                                     "content": '{"tool": "read_file", "input": {"path": "a.txt"}}'}
    # every $ref points at a hoisted definition
    schema = action_schema(list(tools.tools.values()))
    import json as _json
    import re as _re
    for ref in _re.findall(r'"\$ref": "#/\$defs/([^"]+)"', _json.dumps(schema)):
        assert ref in schema.get("$defs", {})


def test_json_mode_bad_output_becomes_parse_error():
    from harness.text_tools import parse_json_action

    assert parse_json_action('{"final": "done"}') == ("done", [])
    _, calls = parse_json_action('{"oops": 1}')
    assert calls[0].parse_error
    _, calls = parse_json_action("not json")
    assert calls[0].parse_error
