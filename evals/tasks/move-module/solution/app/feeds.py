from app import helpers


def feed_id(name):
    return 'feed:' + helpers.slug(name)
