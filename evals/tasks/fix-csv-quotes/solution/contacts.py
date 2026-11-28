import csv


def load_contacts(path):
    """Read name,city rows (with a header) into a list of dicts."""
    with open(path, encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f) if any(r.values())]
