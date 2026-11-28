from crm.models import Customer

def to_dict(c: Customer):
    return {'name': c.name}
