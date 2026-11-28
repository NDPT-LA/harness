def unique(items, key=None):
    """Items without duplicates, keeping the first occurrence and the original order.
    With `key`, two items are duplicates when key(item) is equal.

    >>> unique([3, 1, 3, 2, 1])
    [3, 1, 2]
    """
    seen, out = set(), []
    for item in items:
        k = key(item) if key else item
        if k not in seen:
            seen.add(k)
            out.append(item)
    return out
