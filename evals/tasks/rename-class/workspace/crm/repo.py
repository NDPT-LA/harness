from crm.models import Cust

STORE = {}

def add(name):
    STORE[name] = Cust(name)
    return STORE[name]
