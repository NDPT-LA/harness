from app import utils


def feed_id(name):
    return 'feed:' + utils.slug(name)
