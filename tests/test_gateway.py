import json
import threading
import urllib.error
import urllib.request

import anthropic
import openai
import pytest
from fakes import FakeClient, claude, resp, text, tool_use
from test_routing import FakeOpenAI, local_provider

from harness.gateway import Gateway, make_server
from harness.redaction import RedactingProvider, Redactor
from harness.router import Router
from harness.sensitivity import Detector, Level

KEY = "sk-ant-api03-" + "x" * 40


def serve(providers, token=""):
    gw = Gateway(Router(providers), Detector(), log=lambda m: None)
    srv = make_server(gw, port=0, token=token)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def cloud(client):
    return claude(client, clearance=Level.INTERNAL)


def test_openai_client_public_data_goes_to_the_cloud_with_tool_calls():
    upstream = FakeClient(resp("tool_use", text("Let me look."), tool_use("toolu_1", "read_file", {"path": "a.txt"})))
    local = FakeOpenAI()
    srv, url = serve([cloud(upstream), local_provider(local)])
    try:
        c = openai.OpenAI(base_url=url + "/v1", api_key="x")
        raw = c.chat.completions.with_raw_response.create(
            model="anything", messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "read a.txt"}],
            tools=[{"type": "function", "function": {"name": "read_file", "description": "read",
                                                     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}])
        r = raw.parse()
        assert raw.headers["x-harness-provider"].startswith("claude") and raw.headers["x-harness-level"] == "public"
        call = r.choices[0].message.tool_calls[0]
        assert r.choices[0].finish_reason == "tool_calls" and call.id == "toolu_1"
        assert json.loads(call.function.arguments) == {"path": "a.txt"}
        sent = upstream.requests[0]
        assert sent["tools"][0]["name"] == "read_file" and local.requests == []
    finally:
        srv.shutdown()


def test_anthropic_client_with_a_secret_is_answered_by_the_local_model_streaming():
    upstream = FakeClient()
    local = FakeOpenAI(("The key is configured.", [], "stop"))
    srv, url = serve([cloud(upstream), local_provider(local)])
    try:
        c = anthropic.Anthropic(base_url=url, api_key="x")
        with c.messages.stream(model="claude-opus-5-5", max_tokens=100,
                               messages=[{"role": "user", "content": f"is this key ok? {KEY}"}]) as s:
            chunks = list(s.text_stream)
            final = s.get_final_message()
        assert "".join(chunks) == "The key is configured." and final.stop_reason == "end_turn"
        assert upstream.requests == [] and len(local.requests) == 1  # never reached the cloud
    finally:
        srv.shutdown()


def test_tool_round_trip_in_anthropic_format():
    local = FakeOpenAI(("", [("call_9", "run_shell", '{"command": "ls"}')], "tool_calls"), ("Two files.", [], "stop"))
    srv, url = serve([local_provider(local)])
    try:
        c = anthropic.Anthropic(base_url=url, api_key="x")
        tools = [{"name": "run_shell", "description": "run", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}]
        first = c.messages.create(model="m", max_tokens=50, tools=tools, messages=[{"role": "user", "content": "list"}])
        use = next(b for b in first.content if b.type == "tool_use")
        assert first.stop_reason == "tool_use" and use.input == {"command": "ls"}
        second = c.messages.create(model="m", max_tokens=50, tools=tools, messages=[
            {"role": "user", "content": "list"},
            {"role": "assistant", "content": [b.model_dump() for b in first.content]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use.id, "content": "a.py\nb.py"}]}])
        assert second.content[0].text == "Two files."
        msgs = local.requests[1]["messages"]
        assert msgs[-1] == {"role": "tool", "tool_call_id": "call_9", "content": "a.py\nb.py"}
    finally:
        srv.shutdown()


def test_masked_cloud_gets_placeholders_client_gets_real_values():
    upstream = FakeClient(resp("end_turn", text("Reply to <EMAIL_1> tomorrow.")))
    masked = RedactingProvider(cloud(upstream), Redactor(Detector()))
    srv, url = serve([masked])
    try:
        c = openai.OpenAI(base_url=url + "/v1", api_key="x")
        stream = c.chat.completions.create(model="m", stream=True, messages=[
            {"role": "user", "content": "Draft a reply to an.nguyen@gmail.com"}])
        out = "".join(ch.choices[0].delta.content or "" for ch in stream if ch.choices)
        assert out == "Reply to an.nguyen@gmail.com tomorrow."
        sent = json.dumps(upstream.requests[0]["messages"])
        assert "an.nguyen@gmail.com" not in sent and "<EMAIL_1>" in sent
    finally:
        srv.shutdown()


def test_nothing_cleared_is_a_403_in_the_clients_format():
    srv, url = serve([cloud(FakeClient())])
    try:
        with pytest.raises(anthropic.PermissionDeniedError) as e:
            anthropic.Anthropic(base_url=url, api_key="x", max_retries=0).messages.create(
                model="m", max_tokens=10, messages=[{"role": "user", "content": KEY}])
        assert "harness gateway" in str(e.value)
    finally:
        srv.shutdown()


def test_token_required_when_set():
    srv, url = serve([cloud(FakeClient(resp("end_turn", text("hi"))))], token="s3cret")
    try:
        req = urllib.request.Request(url + "/v1/models")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 401
        ok = openai.OpenAI(base_url=url + "/v1", api_key="s3cret").models.list()
        assert [m.id for m in ok.data] == ["claude"]
    finally:
        srv.shutdown()
