"""Offline experiment: bring a second runner to the flag after a failed probe."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.models.flag_signal import draws
from junqi.models.policy import encode
from junqi.search import matched
from junqi.search.attack import prove
from junqi.search.endgame import captures, terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check
from junqi.search.quiet_tempo import distance
from junqi.search.rescue import Defence
from junqi.search.safety import choices


@dataclass(frozen=True)
class Route:
    move: tuple[int, int]
    before: int
    remaining: int
    exposed: bool


def target(v):
    """Only the first response after the first unsuccessful HQ attack."""
    check(v)
    if len(v.history) < 2:
        return
    side, _, dst, result, *_ = v.history[-2]
    if side or dst not in (1, 3) or result not in (1, 2, 3):
        return
    if any(not e[0] and e[2] in (1, 3) for e in v.history[:-2]):
        return
    return 4 - dst


def takers(g, move):
    board = after(g.possible, *move)
    return captures(board, move[1], g, moves(board, 1))


def exposed(g, move):
    return any(takers(g, move))


def certain_takers(v, move):
    """One legal reply removes this runner, even when it only trades.

    The same source must be able to make the move for every supported
    identity. A possible railway turn only counts for a proven engineer.
    """
    check(v)
    if move not in v.actions or v.board[move[1]] or v.quiet >= 69:
        raise ValueError("expected a legal quiet move before the draw")
    g = Guard(v, Evidence(v.history))
    return {i for i, ranks in takers(g, move) if ranks == g.known[i]}


@torch.no_grad()
def proposal(actor, v, old):
    flag = target(v)
    if flag is None or old not in v.actions or v.board[old[1]]:
        return
    g = Guard(v, Evidence(v.history))
    if (
        g.known.get(flag) != {12}
        or g.forced
        or g.danger
        or terminal_moves(v, g)[0]
        or prove(v, g.known)[1]
    ):
        return
    safe = choices(v, guard=g)
    if old not in safe:
        return

    def left(m, runner=None):
        return distance(
            after(list(v.board), *m), g.known, flag, v.quiet + 1, runner=runner
        )

    # Credit the old move with ANY friendly route. A change must launch
    # the actual runner, not just unblock somebody else.
    before = left(old)
    if before <= 1:
        return
    times = {m: left(m, m[1]) for m in sorted(safe) if m != old and not v.board[m[1]]}
    options = {m for m, t in times.items() if t < before}
    if not options:
        return
    proof = Defence(v, g)
    for depth in (1, 2, 3):
        if proof.check([old], depth, True):
            options = proof.check(sorted(options), depth, True)
        else:
            options -= proof.check(sorted(options), depth, False)
        if not options:
            return
    logits = actor(encode([v], informed=True))[0].tolist()

    def key(m):
        return exposed(g, m), times[m], -logits[v.actions.index(m)], m

    move = min(options, key=key)
    return Route(move, before, times[move], exposed(g, move))


def evaluate(actor, v, old, route):
    boards = list(draws(v, 8, seed=18901))
    return matched.fast(actor, v, old, route.move, boards)


def accept(pairs):
    """Require a strict improvement and no regressions across all eight draws."""
    return (
        len(pairs) == 8
        and all(b >= a for a, b in pairs)
        and any(b > a for a, b in pairs)
    )


def home_reply(v):
    """Did the last reply leave its mover in our half? Canonical history only."""
    return bool(
        v.history
        and v.history[-1][0] == 1
        and v.history[-1][2] >= 30
        and v.history[-1][3] in (0, 1)
    )


class Player:
    """Stateless experiment layered on top of the complete 188 policy."""

    def __init__(self, base, *, hold_home=False):
        self.base = base
        self.hold_home = hold_home
        self.actor = base.actor

    def step(self, own, side, first, events, pending=None):
        from junqi.envs.game import reconstruct, rotate
        from junqi.search.advance140 import State

        move, post = self.base.step(own, side, first, events, pending)
        if (
            pending not in (None, State())
            or post != State()
            or len(events) < 2
            or rotate(events[-2][1:3], side)[1] not in (1, 3)
        ):
            return move, post
        v = reconstruct(own, side, first, events)
        if self.hold_home and home_reply(v):
            return move, post
        old = rotate(move, side)
        route = proposal(self.actor, v, old)
        if route and accept(evaluate(self.actor, v, old, route)):
            return rotate(route.move, side), post
        return move, post
