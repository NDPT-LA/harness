from app.net.settings import MAX_HTTP_RETRIES

DEFAULT_TIMEOUT = 30


def fetch(url, retries=MAX_HTTP_RETRIES):
    ...
