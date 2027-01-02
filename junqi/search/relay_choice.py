"""Use both horizontal views to look for safe alternatives to an exposed engineer."""

from dataclasses import replace

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import reconstruct, rotate
from junqi.models.flag_signal import public
from junqi.search import mine_guard, relay_guard, relay_pair
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.sampling import opening


def mirror(i):
    return i + 4 - 2 * (i % 5) if i >= 0 else i


def reflect(move):
    return mirror(move[0]), mirror(move[1])


def reflection(v):
    """Replay the private formation and already public outcomes, including flags."""
    check(v)
    setup = opening(v)
    h = [
        [p, mirror(i), mirror(j), z, mirror(a), mirror(b)]
        for p, i, j, z, a, b in public(v)
    ]
    other = reconstruct(
        [setup[mirror(i)] for i in range(60)], 0, h[0][0] if h else 0, h
    )
    if set(other.actions) != {reflect(m) for m in v.actions}:
        raise ValueError("asymmetric legal moves")
    return other


def attacked(d, move):
    """Overestimate reach. Keep all occupied cells, including immobile pieces."""
    b = after(d.guard.possible, *move)
    return any(j == move[1] for _, j in moves(b, 1))


@torch.no_grad()
def alternative(actor, v, move):
    check(v)
    if move not in v.actions:
        raise ValueError("illegal move")
    if v.board[move[0]] != 1 or v.board[move[1]]:
        return
    d = Defence(v)
    if not attacked(d, move):
        return
    other = reflection(v)
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    back = dict(zip(other.actions, neural_prior(actor, other), strict=True))

    # In a tie use a common orientation based on our flag, not the physical seat.
    def key(m):
        return -(prior[m] + back[reflect(m)]), m if v.board[56] == 12 else reflect(m)

    for m in sorted(relay_guard.candidates(d), key=key):
        if (
            not v.board[m[1]]
            and not attacked(d, m)
            and mine_guard.holds(d, m, 3, 30000)
        ):
            return m


class Player(relay_pair.Player):
    """Change only a new relay cover, never a compulsory follow-up."""

    def step(self, own, seat, first, h, pending=None):
        action, post = super().step(own, seat, first, h, pending)
        if isinstance(post, relay_pair.Cover):
            m = alternative(self.actor, post.root, post.move)
            if m is not None:
                return rotate(m, seat), replace(post, move=m)
        return action, post
