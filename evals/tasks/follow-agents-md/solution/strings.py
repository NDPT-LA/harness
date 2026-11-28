def shout(text: str) -> str:
    """Return text in upper case with an exclamation mark."""
    return text.upper() + "!"


def is_palindrome(text: str) -> bool:
    """Return True if text reads the same backwards, ignoring case, spaces and punctuation."""
    letters = [c.lower() for c in text if c.isalnum()]
    return letters == letters[::-1]
