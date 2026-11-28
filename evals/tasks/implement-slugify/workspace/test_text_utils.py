from text_utils import slugify


def test_basic():
    assert slugify("Hello World") == "hello-world"


def test_vietnamese():
    assert slugify("Xin chào Việt Nam!") == "xin-chao-viet-nam"
