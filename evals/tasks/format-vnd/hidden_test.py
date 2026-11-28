from money import format_vnd


def test_vnd():
    assert format_vnd(1234567) == "1.234.567 ₫" and format_vnd(0) == "0 ₫"
    assert format_vnd(999) == "999 ₫" and format_vnd(-50000) == "-50.000 ₫" and format_vnd(1000) == "1.000 ₫"
