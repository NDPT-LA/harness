from config import RETRIES, TIMEOUT


def settings():
    return {"timeout": TIMEOUT, "retries": RETRIES}
