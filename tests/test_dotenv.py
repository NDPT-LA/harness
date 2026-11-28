from harness.dotenv import load_dotenv


def test_load_dotenv(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# c\nA=1\nexport B="two words"\nC=x # note\nEMPTY=\nKEEP=new\n')
    for k in ("A", "B", "C", "EMPTY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KEEP", "old")
    assert load_dotenv(f) == ["A", "B", "C"]
    import os
    assert (os.environ["A"], os.environ["B"], os.environ["C"], os.environ["KEEP"]) == ("1", "two words", "x", "old")
    assert load_dotenv(tmp_path / "missing") == []
