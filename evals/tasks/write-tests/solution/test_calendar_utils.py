from calendar_utils import is_leap_year


def test_rules():
    assert is_leap_year(2024) and not is_leap_year(2023)
    assert not is_leap_year(1900) and is_leap_year(2000)
