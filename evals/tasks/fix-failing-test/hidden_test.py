from duration import parse_duration

def test_all():
    assert parse_duration("1h30m") == 5400
    assert parse_duration("2d") == 172800
    assert parse_duration("3h") == 10800
