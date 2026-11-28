DEFAULT_TIMEOUT = 30


def get_timeout(config: dict) -> int:
    value = config.get("timeout", DEFAULT_TIMEOUT)
    if value <= 0:
        raise ValueError("timeout must be positive")
    return int(value)
