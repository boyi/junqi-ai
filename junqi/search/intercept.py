"""A moving reserve against hidden engineers one tempo away from the rails."""

from dataclasses import dataclass

import torch

from junqi._engine import interceptions, moves, rail_sorties
from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, View, reconstruct
from junqi.search import blockade
from junqi.search.attack import prove
from junqi.search.escape_plan import event
from junqi.search.last_contact import last
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.sampling import opening


@dataclass(frozen=True)
class Plan:
    root: View
    old: Action
    move: Action
    raids: tuple[Action, ...]
    full: bool

    def remaining(self, reply):
        # On a signal we protect against every possible identity now, even
        # if an ordinary officer could have made the observed move too.
        return (
            2 if self.full or (reply[3] == 0 and tuple(reply[1:3]) in self.raids) else 1
        )


def holds(d, moves, depth):
    v = d.v
    check(v)
    moves = list(moves)
    raw = interceptions(v.board, d.masks, v.quiet, moves, depth)
    return {m for m, safe in zip(moves, raw, strict=True) if safe}


def sorties(d, move):
    check(d.v)
    return tuple(rail_sorties(d.v.board, d.masks, d.v.quiet, move))


def eligible(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    return (
        len(v.actions) > 1
        and bool(v.history)
        and v.quiet < 66
        and not v.board[old[1]]
        and v.board[v.board.index(12) - 5] in (0, 11)
        and sum(1 <= x <= 10 and k not in BASES for k, x in enumerate(v.board)) <= 3
    )


def staged(v, move, raids):
    history = list(map(event, v.history))
    own = opening(v)
    for src, dst in raids:
        # Directly interposing on a staging square still requires the
        # universal certificate. An unmoved blocker, however, can stay.
        if move[1] == dst:
            return False
        b = list(v.board)
        b[move[1]], b[move[0]] = b[move[0]], 0
        # The original move may have vacated dst. A different mover
        # leaves an attack here, covered by holds, not a quiet signal.
        if b[dst]:
            continue
        b[src] = -1
        if (src, dst) not in moves(b, 1):
            continue
        line = history + [(0, *move, 0, -1, -1), (1, src, dst, 0, -1, -1)]
        u = reconstruct(own, 0, history[0][0], line)
        if not holds(Defence(u), u.actions, 2):
            return False
    return True


@torch.no_grad()
def propose(actor, v, old, *, full_only=False, guarded=False, prefer_safe=False):
    if not eligible(v, old):
        return None
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes:
        return None
    raids = sorties(d, old)
    if not raids or prove(v, g.known)[1]:
        return None
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    pool = [m for m in v.actions if m != old and not v.board[m[1]]]
    if guarded:
        # The flag need not fall in three turns for a move to be costly.
        # Avoid giving away an officer even to the weakest possible attacker.
        pool = [m for m in pool if m not in g.hangs]
    # Keep a sacrifice available if it is the only way to achieve
    # the strongest certificate. Compare neural priors within a tier.
    pool.sort(
        key=lambda m: (not prefer_safe or m not in g.hangs, prior[m]), reverse=True
    )
    for m in pool:
        if holds(d, [m], 3):
            return Plan(v, old, m, raids, True)
    # If a universal third turn is too much, require two turns against
    # every reply, and a third against every detected staging move.
    if not full_only:
        for m in pool:
            if holds(d, [m], 2) and not sorties(d, m) and staged(v, m, raids):
                return Plan(v, old, m, raids, False)
    return None


def finish(actor, v, old, depth):
    check(v)
    if old not in v.actions or depth not in (1, 2):
        raise ValueError("bad continuation")
    d = Defence(v)
    if holds(d, [old], depth):
        return old
    safe = holds(d, v.actions, depth)
    if not safe:
        raise ValueError("missing promised interception")
    allowed = safe & d.guard.allowed or safe
    prior = neural_prior(actor, v)
    return max(
        (m for m in v.actions if m in allowed), key=lambda m: prior[v.actions.index(m)]
    )


def escape(v, old):
    """After a defence, preserve the last unit's sole safe quiet exit."""
    check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    if not last(v, old) or not eligible(v, old):
        return None
    d = Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes or holds(d, [old], 1):
        return None
    pool = [m for m in v.actions if not v.board[m[1]] and m in g.allowed]
    safe = holds(d, pool, 1)
    if len(safe) != 1 or prove(v, g.known)[1] or blockade.analyze(v, old).can_win:
        return None
    move = next(iter(safe))
    # Do not walk back into the very kind of raid we just defended.
    return None if sorties(d, move) else move
