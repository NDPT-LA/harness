from datetime import date

import pytest

from dates import parse_date


def test_formats():
    assert parse_date("2026-11-28") == date(2026, 11, 28)
    assert parse_date(" 28/11/2026 ") == date(2026, 11, 28)
    assert parse_date("01/02/2026") == date(2026, 2, 1)  # day first
    for bad in ("11/28/2026", "28-11-2026", "", "tomorrow"):
        with pytest.raises(ValueError):
            parse_date(bad)
