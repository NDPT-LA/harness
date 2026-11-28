import time

from svc.pacing import next_gap


def fetch(do, attempts: int = 4):
    for n in range(attempts):
        try:
            return do()
        except OSError:
            time.sleep(next_gap(n))
    raise RuntimeError("gave up")
