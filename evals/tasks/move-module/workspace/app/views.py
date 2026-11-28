from app.utils import slug


def page_url(title):
    return '/p/' + slug(title)
