from harness.tools.builtin import Workspace, default_registry

USERS = "USERS = {}\n\n\ndef get_usr(user_id):\n    return USERS.get(user_id)\n"
ORDERS = "from shop.users import get_usr\n\n\ndef owner(o):\n    return get_usr(o['user_id'])\n"


def setup(tmp_path):
    (tmp_path / "shop").mkdir()
    (tmp_path / "shop" / "users.py").write_text(USERS)
    (tmp_path / "shop" / "orders.py").write_text(ORDERS)
    (tmp_path / "shop" / "old.py").write_text("x = 1\n")
    return default_registry(Workspace(tmp_path))


PATCH = """*** Begin Patch
*** Update File: shop/users.py
@@ def get_usr(user_id):
-def get_usr(user_id):
+def get_user(user_id):
     return USERS.get(user_id)
*** Update File: shop/orders.py
-from shop.users import get_usr
+from shop.users import get_user
@@ def owner(o):
-    return get_usr(o['user_id'])
+    return get_user(o['user_id'])
*** Add File: shop/NOTES.md
+renamed get_usr -> get_user
*** Delete File: shop/old.py
*** End Patch"""


def test_multi_file_patch(tmp_path):
    out = setup(tmp_path).run("apply_patch", {"patch": PATCH})
    assert not out.is_error, out.content
    assert out.content.startswith("Patched: shop/users.py, shop/orders.py, shop/NOTES.md, shop/old.py")
    assert "def get_user(user_id):" in (tmp_path / "shop" / "users.py").read_text()
    assert "get_usr" not in (tmp_path / "shop" / "orders.py").read_text()
    assert (tmp_path / "shop" / "NOTES.md").read_text() == "renamed get_usr -> get_user\n"
    assert not (tmp_path / "shop" / "old.py").exists()


def test_atomic_when_a_hunk_does_not_match(tmp_path):
    reg = setup(tmp_path)
    bad = PATCH.replace("-    return get_usr(o['user_id'])", "-    return get_usr(o['WRONG'])")
    out = reg.run("apply_patch", {"patch": bad})
    assert out.is_error and "hunk 2 does not match" in out.content
    assert (tmp_path / "shop" / "users.py").read_text() == USERS  # first file untouched too
    assert (tmp_path / "shop" / "old.py").exists()


def test_indentation_tolerant_hunk(tmp_path):
    reg = setup(tmp_path)
    patch = "*** Update File: shop/users.py\n-def get_usr(user_id):\n-return USERS.get(user_id)\n+def get_usr(user_id):\n+return USERS.get(user_id, 'nobody')\n"
    out = reg.run("apply_patch", {"patch": patch})
    assert not out.is_error and "ignoring indentation" in out.content
    assert "    return USERS.get(user_id, 'nobody')" in (tmp_path / "shop" / "users.py").read_text()


def test_git_dir_is_off_limits(tmp_path):
    out = setup(tmp_path).run("apply_patch", {"patch": "*** Add File: .git/hooks/post-commit\n+evil\n"})
    assert out.is_error and ".git" in out.content
