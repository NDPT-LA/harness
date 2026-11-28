from crm.api import create
from crm.export import to_dict
from crm.models import Customer
from crm.report import names


def test_rename():
    c = create("an")
    assert isinstance(c, Customer) and to_dict(c) == {"name": "an"} and names() == ["an"]
