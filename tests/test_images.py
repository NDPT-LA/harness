import base64
import json

from fakes import FakeClient, claude, resp, text
from test_routing import FakeOpenAI, local_provider

from harness.agent import Agent
from harness.mentions import expand
from harness.providers.openai_compat import OpenAICompatProvider, OpenAIConfig
from harness.redaction import RedactingProvider, Redactor
from harness.sensitivity import Level
from harness.sessions import SessionStore
from harness.tools.builtin import Workspace, default_registry
from harness.transcript import Image, UserMessage, message_from_dict, message_to_dict

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def test_mentions_attach_images_and_inline_text(tmp_path):
    (tmp_path / "shot.png").write_bytes(PNG)
    (tmp_path / "app.py").write_text("print('hi')\n")
    task, images, notes = expand("why? @shot.png and @app.py, not @missing.txt", tmp_path)
    assert [i.media_type for i in images] == ["image/png"] and images[0].source == "shot.png"
    assert '<file path="app.py">\nprint(\'hi\')\n</file>' in task and "@missing.txt" in task
    assert notes == ["attached image shot.png", "attached app.py"]


def test_images_raise_the_level_and_survive_the_session(tmp_path):
    store = SessionStore(tmp_path / "s")
    session = store.create()
    client = FakeClient(resp("end_turn", text("A red pixel.")))
    agent = Agent(claude(client), default_registry(Workspace(tmp_path)), session=session)
    agent.run("what is this?", [Image("image/png", base64.b64encode(PNG).decode(), "shot.png")])
    assert agent.level == Level.INTERNAL and agent.residual == Level.INTERNAL  # unmaskable
    first = client.requests[0]["messages"][0]["content"]
    assert first[0]["type"] == "image" and first[0]["source"]["media_type"] == "image/png"
    assert first[1] == {"type": "text", "text": "what is this?"}
    loaded = store.load(session.id).transcript[0]
    assert isinstance(loaded, UserMessage) and loaded.images[0].source == "shot.png"


def test_image_path_rules_apply(tmp_path):
    agent = Agent(claude(FakeClient(resp("end_turn", text("ok")))), default_registry(Workspace(tmp_path)))
    agent.run("look", [Image("image/png", "AAAA", "secrets/passport.png")])
    assert agent.level == Level.RESTRICTED


def test_openai_rendering_with_and_without_vision():
    m = UserMessage("see", images=[Image("image/png", "AAAA", "a.png")])
    blind = local_provider(FakeOpenAI())
    seeing = OpenAICompatProvider(FakeOpenAI(), OpenAIConfig(model="gemini", vision=True), id="g")
    assert "1 image(s) omitted" in blind.render("s", [m])[1]["content"]
    parts = seeing.render("s", [m])[1]["content"]
    assert parts[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert message_from_dict(json.loads(json.dumps(message_to_dict(m)))) == m
    red = RedactingProvider(blind, Redactor())._redact_message(m)
    assert red.images == m.images


def test_gateway_passes_inline_images_and_counts_them(tmp_path):
    import threading

    import openai

    from harness.gateway import Gateway, make_server
    from harness.router import Router
    from harness.sensitivity import Detector

    up = FakeClient(resp("end_turn", text("A pixel.")))
    gw = Gateway(Router([claude(up, clearance=Level.INTERNAL)]), Detector(), log=lambda m: None)
    srv = make_server(gw, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = openai.OpenAI(base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", api_key="x")
        url = "data:image/png;base64," + base64.b64encode(PNG).decode()
        raw = c.chat.completions.with_raw_response.create(model="m", messages=[{"role": "user", "content": [
            {"type": "text", "text": "what is it?"}, {"type": "image_url", "image_url": {"url": url}}]}])
        assert raw.headers["x-harness-level"] == "internal" and raw.parse().choices[0].message.content == "A pixel."
        block = up.requests[0]["messages"][0]["content"][0]
        assert block["type"] == "image" and block["source"]["data"] == base64.b64encode(PNG).decode()
    finally:
        srv.shutdown()
