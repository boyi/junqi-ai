"""Try a faster flag attack at most once, without superseding earlier plans."""

from dataclasses import dataclass, field

import torch

from junqi.envs.game import reconstruct, rotate
from junqi.search import delayed_entry as entry
from junqi.search.advance140 import State
from junqi.search.flag_window import windows

p = entry.p


def safe(v, c):
    """Keep immediate and proven attacks and respect the original defensive horizon."""
    p.check(v)
    if (
        v.board[c.wait[1]]
        or c.wait not in v.actions
        or c.attack not in v.actions
        or not entry.eligible(v.board, v.quiet, c.attack)
    ):
        raise ValueError("invalid pair")
    d = p.Defence(v)
    if (
        p.blockade.analyze(v, c.wait).can_win
        or windows(v, [c.wait])[c.wait]
        or p.prove(v, d.guard.known)[1]
        or not p.holds(d, [c.attack], 1)
    ):
        return False
    both = p.holds(d, [c.wait, c.attack], 2)
    return c.wait not in both or c.attack in both


@dataclass(frozen=True)
class Pending:
    base: State = field(default_factory=State)
    considered: bool = False


class Player:
    """Same weights as 140. Optional decision function receives pre-move features only."""

    def __init__(self, base, accept=None):
        self.base = base
        self.actor = base.actor
        self.accept = accept

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or Pending()
        a, post = self.base.step(own, seat, first, h, s.base)
        if s.considered:
            return a, Pending(post, True)
        v = reconstruct(own, seat, first, h)
        m = rotate(a, seat)
        if v.board[m[1]] or -12 not in v.board or v.quiet >= 65:
            return a, Pending(post)
        c = entry.accelerate(self.actor, v, m)
        if not c:
            return a, Pending(post)
        if (
            s.base == State()
            and post == State()
            and safe(v, c)
            and (self.accept is None or self.accept(entry.features(self.actor, v, c)))
        ):
            return rotate(c.attack, seat), Pending(post, True)
        return a, Pending(post, True)
