import time


def wait(seconds: float) -> None:
    """Sleep (kept separate so tests can patch it)."""
    time.sleep(seconds)


def deadline(timeout: float) -> float:
    return time.monotonic() + timeout
