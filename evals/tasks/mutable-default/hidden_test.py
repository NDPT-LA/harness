from tags import add_tag


def test_no_leak():
    assert add_tag("a") == ["a"] and add_tag("b") == ["b"]
    mine = ["x"]
    assert add_tag("y", mine) is mine and mine == ["x", "y"]
