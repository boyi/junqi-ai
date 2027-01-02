"""One observer, one incursion, two choices. Always order as hit then quiet."""

from dataclasses import dataclass

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, View
from junqi.search import blockade
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.reflection import action
from junqi.search.rescue import Defence


@dataclass(frozen=True)
class Pair:
    view: View
    hit: Action
    quiet: Action

    def other(self, old):
        if old == self.hit:
            return self.quiet
        if old == self.quiet:
            return self.hit
        raise ValueError("not a paired action")


def available(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    if len(v.history) < 14 or v.quiet >= 60 or old[1] in BASES:
        return False
    side, _, j, *_ = v.history[-1]
    return (
        side == 1
        and j >= 30
        and j not in BASES
        and v.board[j] == -13
        and (not v.board[old[1]] or (old[1] == j and 2 <= v.board[old[0]] <= 9))
        and any(t == j and 2 <= v.board[i] <= 9 for i, t in v.actions)
    )


def choose(actor, v, old):
    """Pick the highest prior legal alternative of the opposite kind."""
    if not available(v, old):
        return
    d = Defence(v)
    g = d.guard
    allowed = g.allowed - g.waste - g.hangs - g.losses
    if (
        g.forced
        or g.danger
        or g.probes
        or old not in allowed
        or blockade.analyze(v, old).can_win
    ):
        return
    j = v.history[-1][2]
    if old[1] == j:
        options = [
            m
            for m in v.actions
            if m in allowed and m[1] not in BASES and not v.board[m[1]]
        ]
    else:
        options = [
            m
            for m in v.actions
            if m in allowed and m[1] == j and 2 <= v.board[m[0]] <= 9
        ]
    if not options:
        return
    prior = dict(zip(v.actions, neural_prior(actor, v), strict=True))
    alternative = max(options, key=prior.__getitem__)
    if old[1] == j:
        return Pair(v, old, alternative)
    return Pair(v, alternative, old)


def canonical(actor, v, old):
    """No seat, game number, referee board, result or actual continuation."""
    if not available(v, old):
        return
    flip = v.board.index(12) % 5 < 2
    v, old = (mirror(v), action(old)) if flip else (v, old)
    if pair := choose(actor, v, old):
        return pair, old, flip
