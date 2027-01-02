"""A single decision per game, with real defence continuations retained."""

from dataclasses import dataclass

from junqi._engine import moves
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.models.clock207 import predict
from junqi.models.race207 import Position
from junqi.search import blockade, mine_guard
from junqi.search.advance140 import State
from junqi.search.guard import after, entrances
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.reflection import action
from junqi.search.rescue import Defence


def eligible(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("unexpected reference move")
    return (
        len(v.history) >= 30
        and v.history[-1][0] == 1
        and not v.board[old[1]]
        and v.quiet < 50
        and 1 <= len({i for i, _ in v.actions}) <= 8
        and sum(r < 0 for r in v.board) <= 13
    )


@dataclass(frozen=True)
class Proposal:
    move: Action
    expected: float
    attack: float
    defence: float
    floor: float

    @property
    def margin(self):
        return self.expected + 0.35 * (self.attack + self.defence)


def ranked(models, x, options, *, auxiliary=True):
    """The incumbent is row zero. Rank only by differences on this position."""
    end, soon = predict(models, x)
    value = end[:, :, 2] + end[:, :, 1] * 0.5
    delta = value - value[:, 0:1]
    attack = soon[:, :, 3:].sum(-1).mean(0)
    danger = soon[:, :, :2].sum(-1).mean(0)
    candidates = []
    for j, m in enumerate(options, 1):
        r = Proposal(
            m,
            float(delta[:, j].mean()),
            float(attack[j] - attack[0]) if auxiliary else 0.0,
            float(danger[0] - danger[j]) if auxiliary else 0.0,
            float(delta[:, j].min()),
        )
        if r.expected < 0.075 or r.floor < 0.025:
            continue
        if auxiliary and (
            r.attack + r.defence < 0.065 or min(r.attack, r.defence) < -0.025
        ):
            continue
        candidates.append(r)
    return sorted(candidates, key=lambda r: -r.margin)


def choose(v, old, models, *, auxiliary=True, budget=24000):
    if not eligible(v, old):
        return
    if v.board.index(12) % 5 < 2:
        r = choose(mirror(v), action(old), models, auxiliary=auxiliary, budget=budget)
        if r:
            return Proposal(action(r.move), r.expected, r.attack, r.defence, r.floor)
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.probes:
        return
    options = sorted(
        m
        for m in g.allowed
        if m != old and m not in g.hangs and not v.board[m[1]] and m[1] not in BASES
    )
    if not options:
        return
    position = Position(v)
    x = [position.row(m) for m in (old, *options)]
    candidates = ranked(models, x, options, auxiliary=auxiliary)
    if not candidates or blockade.analyze(v, old).can_win:
        return
    for r in candidates:
        if mine_guard.holds(d, r.move, 3, budget):
            return r


def at_gate(v, m):
    """Can this engineer reach an entrance to the disclosed flag after moving?

    This ignores the intervening reply. No guarantee of a capture or a win.
    """
    check(v)
    i, j = m
    if -12 not in v.board or v.board[i] != 1 or v.board[j] or m not in v.actions:
        return False
    gates = entrances(v.board.index(-12))
    return any(a == j and z in gates for a, z in moves(after(list(v.board), i, j), 0))


def proposal(v, old, models, *, auxiliary=True, gate=False):
    if gate and (
        not eligible(v, old)
        or -12 not in v.board
        or not any(v.board[i] == 1 and at_gate(v, (i, j)) for i, j in v.actions)
    ):
        return
    r = choose(v, old, models, auxiliary=auxiliary)
    if r and (not gate or at_gate(v, r.move)):
        return r


class Player:
    """Allocate per game. Other than the first intervention play the frozen base."""

    def __init__(self, base, models, *, auxiliary=True, gate=False):
        self.base = base
        self.models = models
        self.auxiliary = auxiliary
        self.gate = gate
        self.change = None

    def step(self, own, seat, f, h, pending=None):
        a, post = self.base.step(own, seat, f, h, pending)
        if (
            self.change
            or not free(pending)
            or not isinstance(post, State)
            or not free(post)
        ):
            return a, post
        old = rotate(a, seat)
        v = reconstruct(own, seat, f, h)
        r = proposal(v, old, self.models, auxiliary=self.auxiliary, gate=self.gate)
        if not r:
            return a, post
        self.change = (len(h), old, r)
        return rotate(r.move, seat), mine_guard.Pending(post, v, r.move, 2)
