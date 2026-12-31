"""Only one piece can move. Is there a unique move covering the next reply?"""

from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def protect(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal move")
    if len(v.actions) < 2 or len({i for i, _ in v.actions}) != 1:
        return old
    safe = Defence(v).check(v.actions, 1, True)
    return min(safe) if len(safe) == 1 else old
