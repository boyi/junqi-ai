"""Independent root draws to decide whether to intercept a recent incursion."""

from collections import Counter
from copy import copy
from dataclasses import dataclass

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.search import blockade, mine_guard
from junqi.search.advance140 import State
from junqi.search.evidence import combat
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.reflection import action
from junqi.search.rescue import Defence
from junqi.search.tree import Search


class Draw(Search):
    """Share frozen networks. Change only the draw at this root, never other views."""

    def __init__(self, original, root, number):
        if type(original) is not Search or number < 0:
            raise ValueError("expected a frozen search and nonnegative index")
        self.__dict__.update(vars(original))
        self.root_view = root
        self.suffix = f"/208/{number}".encode()

    def _search(self, actor, v, *args, tag=b""):
        if v == self.root_view:
            tag += self.suffix
        return super()._search(actor, v, *args, tag=tag)


@torch.no_grad()
def votes(actor, v, start, n):
    check(v)
    prior = neural_prior(actor, v)
    selected = []
    for k in range(start, start + n):
        probe = copy(actor)
        probe.search = Draw(actor.search, v, k)
        dist = probe.search.refine(probe, v, prior.copy())
        selected.append(v.actions[dist.index(max(dist))])
    return tuple(selected)


def available(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    if not v.history or v.board[old[1]] or v.quiet >= 64:
        return False
    side, _, j, *_ = v.history[-1]
    return (
        side == 1
        and j >= 45
        and j not in BASES
        and v.board[j] == -13
        and any(t == j for _, t in v.actions)
    )


def targets(d):
    g = d.guard
    if g.forced or g.danger or g.probes:
        return ()
    v = d.v
    j = v.history[-1][2]
    result = []
    for m in sorted(g.allowed):
        if m[1] != j or m in g.hangs or m in g.waste:
            continue
        fights = {combat(v.board[m[0]], r) for r in g.known[j]}
        if 1 in fights or fights == {3}:
            result.append(m)
    return tuple(result)


def majority(choices):
    if not choices:
        raise ValueError("empty panel")
    m, n = Counter(choices).most_common(1)[0]
    return m if n * 2 > len(choices) else None


@dataclass(frozen=True)
class Panel:
    ballots: tuple[Action, ...]
    approved: tuple[Action, ...]

    def offer(self):
        m = majority(self.ballots)
        return m if m in self.approved else None

    def reflected(self):
        return Panel(
            tuple(map(action, self.ballots)), tuple(map(action, self.approved))
        )


def panel(actor, v, old, start=0, n=5):
    if not available(v, old):
        return None
    if n not in (1, 5, 10) or start < 0:
        raise ValueError("invalid panel")
    if v.board.index(12) % 5 < 2:
        result = panel(actor, mirror(v), action(old), start, n)
        return result.reflected() if result else None
    d = Defence(v)
    candidates = targets(d)
    if not candidates or blockade.analyze(v, old).can_win:
        return None
    selected = votes(actor, v, start, n)
    safe = tuple(
        m for m in candidates if m in selected and mine_guard.holds(d, m, 3, 24000)
    )
    return Panel(selected, safe)


class Player:
    """A single change per game, forwarding the certificate for two more rounds."""

    def __init__(self, base, n=5):
        if n not in (1, 5):
            raise ValueError("choose one or five draws")
        self.base = base
        self.n = n
        self.change = None

    def step(self, own, seat, first, h, pending=None):
        args = own, seat, first, h
        move, post = self.base.step(*args, pending)
        if (
            self.change
            or not free(pending)
            or not isinstance(post, State)
            or not free(post)
        ):
            return move, post
        old = rotate(move, seat)
        v = reconstruct(*args)
        p = panel(self.base.actor, v, old, n=self.n)
        if not p or not (new := p.offer()):
            return move, post
        self.change = (len(h), old, new, p)
        return rotate(new, seat), mine_guard.Pending(post, v, new, 2)
