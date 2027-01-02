"""Shelter our army commander from a newly arrived, probable marshal."""

import torch

from junqi._engine import moves
from junqi.envs.game import CAMPS, reconstruct, rotate
from junqi.search import blockade, margin, mine_guard, rail_escape, relay_guard
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.riposte import belief


@torch.no_grad()
def options(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if v.board[old[1]] or not v.history or v.quiet >= 65 or 8 not in v.board[30:]:
        return
    officer = v.board.index(8)
    side, _, source = v.history[-1][:3]
    if not side or officer == old[0] or officer in CAMPS or v.board[source] != -13:
        return
    # Test reach with a marshal's mobility. A railway turn is not a threat.
    board = after(list(v.board), *old)
    board[source] = -9
    if (source, officer) not in moves(board, 1):
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes or 9 not in g.known[source]:
        return
    # Do not break a counter-capture, bomb trade or possible winning blockade.
    if (
        not margin.exposed(g, {source: {9: 1.0}}, old, only=officer)
        or blockade.analyze(v, old).can_win
    ):
        return
    camps = [m for m in relay_guard.candidates(d) if m[0] == officer and m[1] in CAMPS]
    if not camps:
        return
    rows = belief(actor.search, v, Evidence(v.history), g.known)
    if rows[source][9] <= 0.5:
        return
    safe = [m for m in camps if mine_guard.holds(d, m, 3, 30000)]
    if safe:
        return safe


class Cover(mine_guard.Pending):
    """Run the remaining two flag-defence checks even after retreating."""


class Player:
    def __init__(self, base):
        self.base = base
        self.actor = base.actor

    def step(self, own, seat, first, h, pending=None):
        action, post = self.base.step(own, seat, first, h, pending)
        if (
            not rail_escape.free(pending)
            or not isinstance(post, State)
            or not rail_escape.free(post)
        ):
            return action, post
        v = reconstruct(own, seat, first, h)
        pool = options(self.actor, v, rotate(action, seat))
        if not pool:
            return action, post
        m = mine_guard.choose(self.actor, v, pool)
        return rotate(m, seat), Cover(post, v, m, 2)
