from seq import unique


def test_unique():
    assert unique([3, 1, 3, 2, 1]) == [3, 1, 2] and unique([]) == []
    assert unique(["An", "an", "Binh"], key=str.lower) == ["An", "Binh"]
    assert unique(iter([1, 1, 2])) == [1, 2]
