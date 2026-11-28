from crm.models import Customer

STORE = {}

def add(name):
    STORE[name] = Customer(name)
    return STORE[name]
