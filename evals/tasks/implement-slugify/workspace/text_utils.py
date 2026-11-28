def slugify(title: str) -> str:
    """Turn a title into a URL slug.

    Lowercase; Vietnamese/accented letters become plain ASCII (đ -> d);
    every run of characters that are not letters or digits becomes one "-";
    no leading or trailing "-".

    >>> slugify("Xin chào Việt Nam!")
    'xin-chao-viet-nam'
    """
    raise NotImplementedError
