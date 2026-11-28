from duration import parse_duration


def test_minutes():
    assert parse_duration("45s") == 45
    assert parse_duration("2m") == 120


def test_hours():
    assert parse_duration("1h30m") == 5400
