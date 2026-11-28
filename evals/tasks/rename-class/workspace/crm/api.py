from crm.models import Cust
from crm import repo

def create(name) -> Cust:
    return repo.add(name)
