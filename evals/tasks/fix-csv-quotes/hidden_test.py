from contacts import load_contacts


def test_quoted(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text('name,city\nAn,Hanoi\n"Tran, Binh",Da Nang\n"Le ""Cu"" C",Hue\n', encoding="utf-8")
    assert load_contacts(p) == [{"name": "An", "city": "Hanoi"}, {"name": "Tran, Binh", "city": "Da Nang"},
                                {"name": 'Le "Cu" C', "city": "Hue"}]
