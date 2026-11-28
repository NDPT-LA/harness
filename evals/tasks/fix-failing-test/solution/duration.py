import re

UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> int:
    """Parse '1h30m', '45s', '2d' into seconds."""
    total = 0
    for amount, unit in re.findall(r"(\d+)([smhd])", text):
        total += int(amount) * UNITS[unit]
    return total
