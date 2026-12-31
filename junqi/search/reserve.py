"""Retain a choice of common continuations when the last defender moves."""

from dataclasses import dataclass

import torch

from junqi._engine import reply_reserve
from junqi.envs.game import Action, View
from junqi.search import intercept as p


@dataclass(frozen=True)
class Exits:
    gaps: frozenset[tuple[Action, int]]
    narrow: int
    single: int

    def cost(self):
        return len(self.gaps), self.narrow, self.single


@dataclass(frozen=True)
class Plan:
    root: View
    old: Action
    move: Action
    before: Exits
    after: Exits

    def remaining(self, reply):
        return 1 if (tuple(reply[1:3]), reply[3]) in self.after.gaps else 2

    def strict(self):
        return self.after.gaps < self.before.gaps


def measure(d, m):
    v = d.v
    p.check(v)
    rows = reply_reserve(v.board, d.masks, v.quiet, m)
    if not rows:
        return None
    return Exits(
        frozenset((a, outcome) for a, outcome, _, long in rows if not long),
        sum(len(long) < 2 for _, _, _, long in rows),
        sum(len(short) < 2 for _, _, short, _ in rows),
    )


@torch.no_grad()
def propose(actor, v, old, warned):
    p.check(v)
    if not p.last(v, old) or not p.eligible(v, old):
        return None
    d = p.Defence(v)
    g = d.guard
    if g.danger or g.forced or g.probes or not (warned or p.sorties(d, old)):
        return None
    if p.prove(v, g.known)[1] or p.blockade.analyze(v, old).can_win:
        return None
    before = measure(d, old)
    if not before or not before.gaps:
        return None
    choices = []
    for m in v.actions:
        if m == old or v.board[m[1]] or m not in g.allowed or m in g.hangs:
            continue
        if p.sorties(d, m):
            continue
        after = measure(d, m)
        if after and after.gaps <= before.gaps and after.cost()[:2] < before.cost()[:2]:
            choices.append(Plan(v, old, m, before, after))
    if not choices:
        return None
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    return min(choices, key=lambda x: (x.after.cost(), -prior[x.move]))
