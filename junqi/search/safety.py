"""Final move selection from the acting player’s public evidence and own pieces."""

from junqi.search.attack import prove
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, prefer


def choices(v, *, guard=None, breaches=None):
    """Reuse the same view's rank constraints and deterministic breach set in search."""
    if guard is None:
        guard = Guard(v, Evidence(v.history))
    wins, losses, _ = terminal_moves(v, guard)
    if guard.wins or wins:
        return guard.wins or wins
    if guard.mates and not guard.danger:
        return guard.mates
    _, line = prove(v, guard.known)
    if line:
        # All these first moves have a common winning continuation at the
        # same depth. Keep a sacrifice available if every line requires one.
        return prefer(set(line), guard.legal - guard.losses)
    allowed = prefer(guard.allowed, guard.legal - losses)
    if not guard.forced and not guard.danger:
        if breaches is None:
            breaches = set()
            guard.exposure(v, None, breaches=breaches)
        allowed = prefer(allowed, guard.legal - breaches)
    return allowed


def correct(v, original, prior, *, guard=None, breaches=None):
    allowed = choices(v, guard=guard, breaches=breaches)
    best = max(range(len(original)), key=original.__getitem__)
    if v.actions[best] in allowed:
        return original
    # Neural masks can assign zero to a forced reply. Reopen only proved/safe moves.
    idx = max((i for i, m in enumerate(v.actions) if m in allowed), key=prior.__getitem__)
    return [float(i == idx) for i in range(len(prior))]
