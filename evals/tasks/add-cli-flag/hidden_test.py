import json

from report import main


def test_json(capsys):
    main(["--json"])
    assert json.loads(capsys.readouterr().out) == {"danang": 80, "hanoi": 150}


def test_text_unchanged(capsys):
    main([])
    assert capsys.readouterr().out == "danang: 80\nhanoi: 150\n"
