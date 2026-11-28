from harness.tools.builtin import Workspace, default_registry

SRC = "class A:\n    def f(self):\n        x = 1\n        return x\n\n    def g(self):\n        return 2\n"


def edit(tmp_path, old, new, text=SRC):
    (tmp_path / "a.py").write_text(text)
    out = default_registry(Workspace(tmp_path)).run("edit_file", {"path": "a.py", "old_string": old, "new_string": new})
    return out, (tmp_path / "a.py").read_text()


def test_wrong_indentation_is_matched_and_reindented(tmp_path):
    out, text = edit(tmp_path, "def f(self):\n    x = 1\n    return x", "def f(self):\n    x = 2\n    return x * 2")
    assert not out.is_error and "ignoring indentation" in out.content and "re-indented" in out.content
    assert "    def f(self):\n        x = 2\n        return x * 2\n" in text and "def g" in text


def test_trailing_whitespace_ignored(tmp_path):
    out, text = edit(tmp_path, "x = 1   \n        return x", "x = 3\n        return x", text=SRC)
    assert not out.is_error and "x = 3" in text


def test_ambiguous_fuzzy_match_is_refused(tmp_path):
    out, _text = edit(tmp_path, "return  2", "return 3", text="def a():\n    return 2\ndef b():\n    return 2\n")
    assert out.is_error


def test_ambiguity_after_ignoring_whitespace(tmp_path):
    src = "def a():\n    pass\n\ndef b():\n        pass\n"
    out, text = edit(tmp_path, "  pass", "  return 1", text=src)
    assert out.is_error and text == src


def test_exact_match_still_preferred(tmp_path):
    out, text = edit(tmp_path, "x = 1", "x = 5")
    assert not out.is_error and "ignoring" not in out.content and "x = 5" in text
