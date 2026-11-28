from crm.models import Cust

def to_dict(c: Cust):
    return {'name': c.name}
