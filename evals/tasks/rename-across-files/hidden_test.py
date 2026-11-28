from shop.users import get_user
from shop.orders import order_owner
from shop.report import greeting

def test_renamed():
    assert get_user(1) == "an"
    assert order_owner({"user_id": 2}) == "binh"
    assert greeting(1) == "Hello an" and greeting(9) == "Hello stranger"
