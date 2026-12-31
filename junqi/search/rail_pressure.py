"""A conditional rail scare should not automatically end a viable flag attack."""

from junqi.search.blockade import feasible
from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check


def chance(v, old):
    """A compatible opening permits occupying the opponent's flag entrance."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal attack")
    a, b = old
    if b not in (6, 8) or v.board[b - 5] >= 0:
        return False
    ev = Evidence(v.history)
    options = ev.options.copy()
    flag = ev.at[b - 5]
    options[flag] = options[flag] & {12}
    if v.board[b]:
        target = ev.at[b]
        options[target] = {r for r in options[target] if combat(v.board[a], r) == 1}
    return feasible(options)


def preserve(v, old, signals):
    # Even as an engineer, every suspected piece needs a particular outcome.
    return (
        bool(signals)
        and all(q.results != q.possible for q in signals)
        and chance(v, old)
    )
