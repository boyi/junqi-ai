"""Exploratory recall of a distant defender to the last railway."""

import torch
from junqi._engine import moves

from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.flag_window import windows
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from scripts.window_policy import WindowSearch

RAIL = range(50, 55)


def recall(v, old):
    """Use the same officer's only certified defence against a railway breach.

    A rank must be able to enter the flag approach after the old move,
    and our returning officer must be able to cover it even against the
    strongest compatible attacker. The actual identity is unavailable.
    """
    check(v)
    if old not in v.actions:
        raise ValueError("invalid proposal")
    src, dest = old
    if v.board[dest] or src >= 45 or dest in RAIL or v.quiet >= 68:
        return old
    entry = v.board.index(12) - 5
    if v.board[entry] or not any(v.board[c] < 0 for c in RAIL):
        return old
    returns = [
        m for m in v.actions if m[0] == src and m[1] in RAIL and not v.board[m[1]]
    ]
    if not returns:
        return old
    g = Guard(v, Evidence(v.history))
    if g.forced or g.probes or terminal_moves(v, g)[0] or windows(v, [old])[old]:
        return old
    b = after(g.possible, *old)
    threats = [x for x, y in moves(b, 1) if x in RAIL and y == entry]
    if not threats or any(max(g.known[x]) >= v.board[src] for x in threats):
        return old
    d = Defence(v, g)
    if d.check([old], 2, True):
        return old
    safe = d.check(v.actions, 2, True)
    if len(safe) != 1:
        return old
    (new,) = safe
    if new not in returns or new not in g.allowed:
        return old
    for x in threats:
        position = after(after(g.possible, *new), x, entry)
        if (new[1], entry) not in moves(position, 0):
            return old
    return new


class RecallSearch(WindowSearch):
    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = super().refine(actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        new = recall(v, old)
        return scores if new == old else [float(a == new) for a in v.actions]
