from config import RETRIES, REQUEST_TIMEOUT_S


def settings():
    return {"timeout": REQUEST_TIMEOUT_S, "retries": RETRIES}
