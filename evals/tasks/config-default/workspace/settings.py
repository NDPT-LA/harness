DEFAULT_TIMEOUT = 30


def get_timeout(config: dict) -> int:
    value = config["timeout"]
    if value <= 0:
        raise ValueError("timeout must be positive")
    return int(value)
