from shop import users


def greeting(user_id):
    name = users.get_usr(user_id)
    return f"Hello {name}" if name else "Hello stranger"
