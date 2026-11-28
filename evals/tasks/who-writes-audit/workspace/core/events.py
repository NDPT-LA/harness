from core.storage import append_line

AUDIT = "var/audit.log"


def record_event(user, action):
    append_line(AUDIT, f"{user}\t{action}")
