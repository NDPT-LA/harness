from datetime import date


def parse_date(text: str) -> date:
    return date.fromisoformat(text.strip())
