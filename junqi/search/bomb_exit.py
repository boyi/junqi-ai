"""Free a trapped bomb before a stronger invading officer reaches the flag."""

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS, reconstruct, rotate
from junqi.search import mine_guard, rail_escape
from junqi.search.advance140 import State
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence


def trapped(board):
    """Bomb has no legal move. A quiet move to a camp might free it safely."""
    if 10 not in board[30:] or not any(x == -13 for x in board[30:]):
        return ()
    bombs = {i for i in range(30, 60) if board[i] == 10 and i not in BASES}
    if not bombs:
        return ()
    active = {i for i, _ in moves(board, 0) if board[i] == 10}
    return () if active else tuple(sorted(bombs))


def propose(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal old move")
    if v.board[old[1]] or v.quiet >= 66:
        return
    bombs = trapped(v.board)
    if not bombs:
        return
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes:
        return
    strongest = max(
        (r for x, r in enumerate(v.board) if x not in BASES and r < 10), default=0
    )
    targets = [
        x
        for x, rs in g.known.items()
        if x >= 30 and min(rs) >= max(7, strongest + 1) and max(rs) <= 9
    ]
    if not targets or not trapped(after(list(v.board), *old)):
        return
    options = []
    for m in v.actions:
        i, j = m
        if j not in CAMPS or m not in g.allowed or v.board[j]:
            continue
        b = after(list(v.board), i, j)
        if not any(x in bombs and y == i for x, y in moves(b, 0)):
            continue
        if not mine_guard.holds(d, m, 3, 50000):
            continue
        # Deny an invader the nearest protected post. Prefer a smaller blocker.
        distance = min(abs(x // 5 - j // 5) + abs(x % 5 - j % 5) for x in targets)
        options.append((distance, v.board[i], m))
    if options:
        return min(options)[-1]


class Cover(mine_guard.Pending):
    """190's mine defender will honor the two remaining replies."""


class Player:
    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    def step(self, own, seat, first, h, pending=None):
        a, post = self.base.step(own, seat, first, h, pending)
        if (
            not rail_escape.free(pending)
            or not isinstance(post, State)
            or not rail_escape.free(post)
        ):
            return a, post
        v = reconstruct(own, seat, first, h)
        m = propose(v, rotate(a, seat))
        if m is None:
            return a, post
        return rotate(m, seat), Cover(post, v, m, 2)
