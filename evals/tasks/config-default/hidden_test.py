import pytest

from settings import get_timeout


def test_default_and_rest():
    assert get_timeout({}) == 30 and get_timeout({"timeout": 5}) == 5
    with pytest.raises(ValueError):
        get_timeout({"timeout": 0})
