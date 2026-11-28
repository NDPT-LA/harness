from client import settings
from config import REQUEST_TIMEOUT_S
from util import clamp, double


def test_all():
    assert REQUEST_TIMEOUT_S == 30
    assert settings() == {"timeout": 30, "retries": 3}
    assert clamp(5, 0, 3) == 3 and clamp(-1, 0, 3) == 0 and clamp(2, 0, 3) == 2
    assert double(2) == 4
