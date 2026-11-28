from text_utils import slugify

def test_examples():
    assert slugify("Hello World") == "hello-world"
    assert slugify("Xin chào Việt Nam!") == "xin-chao-viet-nam"
    assert slugify("  Đường   phố --- Hà Nội  ") == "duong-pho-ha-noi"
    assert slugify("C++ & Rust: 2026") == "c-rust-2026"
    assert slugify("---") == ""
