from crm.models import Customer
from crm import repo

def create(name) -> Customer:
    return repo.add(name)
