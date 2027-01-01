"""Public comparison of an officer's attack and one quiet alternative."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.envs.game import Action
from junqi.search import delayed_entry as geometry
from junqi.search import officer_entry as officer
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import Guard, entrances
from junqi.search.sampling import supported


@dataclass(frozen=True)
class Pair:
    attack: Action
    wait: Action

    def other(self, old):
        if old not in (self.attack, self.wait):
            raise ValueError("original not in pair")
        return self.attack if old == self.wait else self.wait


def candidate(board, quiet, old):
    return (
        quiet < 65
        and -12 in board
        and 2 <= board[old[0]] <= 9
        and (not board[old[1]] or officer.possible(board, old, quiet))
    )


def eligible(v, old):
    if not candidate(v.board, v.quiet, old):
        return []
    gate = entrances(v.board.index(-12))
    return [
        (i, j)
        for i, j in v.actions
        if i == old[0] and j in gate and v.board[j] == -13 and not v.moved[j]
    ]


def possible(v, g, attack):
    i, j = attack
    return 11 in g.known[j] and any(combat(v.board[i], r) == 1 for r in g.known[j])


@torch.no_grad()
def propose(actor, v, old):
    officer.follow.check(v)
    if old not in v.actions:
        raise ValueError("illegal original")
    options = eligible(v, old)
    if not options:
        return None
    g = Guard(v, Evidence(v.history))
    if g.forced or g.danger or g.probes or old not in g.allowed:
        return None
    attacks = [m for m in options if m in g.allowed and possible(v, g, m)]
    if not attacks:
        return None
    prior = dict(zip(v.actions, officer.defence.neural_prior(actor, v), strict=True))
    if v.board[old[1]]:
        if old not in attacks:
            return None
        waits = [
            m
            for m in v.actions
            if not v.board[m[1]] and m in g.allowed and m not in g.hangs
        ]
        if waits:
            return Pair(old, max(waits, key=prior.get))
        return None
    return Pair(max(attacks, key=prior.get), old)


def counters(v, attack):
    """Condition on winning the first fight. Only ordinary rails can retake.

    An engineer turning a corner cannot beat an officer. Keep its square
    occupied on the ordinary board even when the engineer is immobile there.
    """
    i, j = attack
    rank = v.board[i]
    h = (*v.history, (0, i, j, 1, rank, -1, -1))
    known = supported(Evidence(h))
    b = geometry.relocate(v.board, attack)
    for k, rs in known.items():
        if min(rs) <= 10:
            b[k] = -2
    reachable = {a for a, t in moves(b, 1) if t == j}
    maybe = {a for a in reachable if any(rank <= r <= 10 for r in known[a])}
    always = {a for a in maybe if all(rank <= r <= 10 for r in known[a])}
    return maybe, always


@torch.no_grad()
def features(base, v, pair):
    """Compute the same vector irrespective of which action was the control."""
    officer.follow.check(v)
    i, j = attack = pair.attack
    wait = pair.wait
    e = Evidence(v.history)
    if (
        attack not in v.actions
        or wait not in v.actions
        or v.board[wait[1]]
        or not officer.possible(v.board, attack, v.quiet)
        or not possible(v, Guard(v, e), attack)
    ):
        raise ValueError("invalid comparison")
    maybe, always = counters(v, attack)
    exposed = geometry.reach(geometry.relocate(v.board, wait), supported(e), wait[1])
    offer = geometry.Offer(
        attack, wait, *[tuple(sorted(x)) for x in (maybe, always, exposed)]
    )
    raw = geometry.features(base.actor, v, offer)
    rank = v.board[i]
    mines = officer.distribution(base.base.nets, v.history) @ officer.MINES.double()
    p = base.actor.search.distribution(e, v.history)[ORIGINS.index(e.at[j])]
    return raw + [
        rank / 10,
        float(mines[j]),
        float(p[: rank - 1].sum()),
        float(p[rank - 1] + p[9]),
        int(not maybe),
        int(rank >= 7),
        int(any(v.board[a] == 1 and t == j for a, t in v.actions)),
        int(any(v.board[a] >= rank and a != i and t == j for a, t in v.actions)),
        int(v.board[v.board.index(12) - 5] == 0),
        int(bool(v.moved[i])),
    ]
