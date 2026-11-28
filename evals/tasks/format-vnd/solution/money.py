def format_vnd(amount: int) -> str:
    """Vietnamese dong: dots between thousands, then a space and the ₫ sign.
    Negative amounts start with '-'.

    >>> format_vnd(1234567)
    '1.234.567 ₫'
    """
    sign = "-" if amount < 0 else ""
    return f"{sign}{abs(amount):,}".replace(",", ".") + " ₫"
