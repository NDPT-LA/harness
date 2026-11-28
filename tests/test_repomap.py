from harness.repomap import build, outline_python, repo_map_tool, startup_map
from harness.sensitivity import Detector
from harness.tools.base import ToolContext
from harness.tools.builtin import Workspace


def make_repo(root):
    (root / "shop").mkdir()
    (root / "shop" / "users.py").write_text(
        "USERS = {}\n\ndef get_usr(user_id: int) -> str:\n    return USERS[user_id]\n\n"
        "class Store(Base):\n    def add(self, name):\n        pass\n    def _hidden(self):\n        pass\n")
    (root / "shop" / "orders.py").write_text("from shop.users import get_usr\n\ndef order(u):\n    return get_usr(u)\n")
    (root / "shop" / "report.py").write_text("from shop.users import get_usr\nprint(get_usr(1))\n")
    (root / "web.ts").write_text("export async function render(props) {\n}\nexport class View {\n}\n")


def test_python_outline_has_signatures():
    lines, names = outline_python("async def f(a, *, b=1) -> int:\n    pass\nclass C:\n    def __init__(self, x): pass\n")
    assert lines == ["async def f(a, *, b=1) -> int", "class C:", "  def __init__(self, x)"]
    assert names == ["f", "C"]


def test_ranking_and_other_languages(tmp_path):
    make_repo(tmp_path)
    text = build(Workspace(tmp_path))
    assert text.splitlines()[0].startswith("shop/users.py  (refs")  # get_usr is used by two other files
    assert "def get_usr(user_id: int) -> str" in text and "_hidden" not in text
    assert "export async function render(props)" in text and "export class View" in text


def test_budget_cuts_and_says_so(tmp_path):
    make_repo(tmp_path)
    text = build(Workspace(tmp_path), budget=120)
    assert "more file(s); call repo_map(path)" in text


def test_startup_map_skips_sensitive_paths(tmp_path):
    make_repo(tmp_path)
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "vault.py").write_text("def master_key():\n    pass\n")
    det = Detector()
    text = startup_map(Workspace(tmp_path), lambda rel: int(det.classify("", rel)[0]))
    assert "get_usr" in text
    if det.classify("", "secrets/vault.py")[0] > 0:
        assert "master_key" not in text


def test_tool(tmp_path):
    make_repo(tmp_path)
    out = repo_map_tool(Workspace(tmp_path)).fn(type("A", (), {"path": "shop"})(), ToolContext())
    assert "shop/orders.py" in out.content and "web.ts" not in out.content
