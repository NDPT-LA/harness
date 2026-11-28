from fakes import FakeClient, claude, resp, text, tool_use

from harness.agent import Agent, AgentConfig
from harness.lessons import Lesson, LessonBook, attach
from harness.sensitivity import Level
from harness.tools.builtin import Workspace, default_registry

LESSON = "When the visible tests pass, also check every case the docstring lists before finishing."


def test_failed_run_writes_a_lesson_and_the_next_run_gets_it(tmp_path):
    book = LessonBook(tmp_path / "lessons.jsonl")
    client = FakeClient(
        resp("tool_use", tool_use("t1", "list_dir", {})),
        resp("tool_use", tool_use("t2", "list_dir", {})),  # max_turns=2 reached
        resp("end_turn", text(LESSON)),                     # the reflection
    )
    agent = attach(Agent(claude(client), default_registry(Workspace(tmp_path)), AgentConfig(max_turns=2)), book)
    assert agent.run("implement slugify in text utils").stop_reason == "max_turns"
    assert [x.text for x in book.all()] == [LESSON]

    client2 = FakeClient(resp("end_turn", text("ok")))
    attach(Agent(claude(client2), default_registry(Workspace(tmp_path))), book).run("fix slugify in text utils")
    first = client2.requests[0]["messages"][0]["content"]
    first = first if isinstance(first, str) else first[0]["text"]
    assert "[Lessons from earlier runs]" in first and LESSON in first


def test_good_runs_and_unrelated_tasks_add_nothing(tmp_path):
    book = LessonBook(tmp_path / "lessons.jsonl")
    book.add(Lesson(LESSON, "implement slugify in text utils", 0, 1.0))
    client = FakeClient(resp("end_turn", text("4")))
    attach(Agent(claude(client), default_registry(Workspace(tmp_path))), book).run("what is 2+2?")
    assert "[Lessons" not in str(client.requests[0]["messages"]) and len(book.all()) == 1


def test_a_lesson_carries_its_level(tmp_path):
    book = LessonBook(tmp_path / "lessons.jsonl")
    book.add(Lesson(LESSON, "implement slugify in text utils", int(Level.RESTRICTED), 1.0))
    agent = attach(Agent(claude(FakeClient(resp("end_turn", text("ok")))), default_registry(Workspace(tmp_path))), book)
    agent.run("implement slugify in text utils again")
    assert agent.level == Level.RESTRICTED
