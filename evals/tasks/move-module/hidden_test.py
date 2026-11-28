from app.feeds import feed_id
from app.helpers import slug
from app.views import page_url


def test_moved():
    assert slug(" Hello World ") == "hello-world"
    assert page_url("A B") == "/p/a-b" and feed_id("News") == "feed:news"
