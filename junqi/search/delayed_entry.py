"""Compare clearing the approach now with spending one turn elsewhere."""

from copy import copy
from dataclasses import dataclass

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS, Action
from junqi.search import intercept as p
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.sampling import supported


def eligible(board, quiet, m):
    i, j = m
    return (
        quiet < 65
        and board[i] == 1
        and board[j] == -13
        and -12 in board
        and j in entrances(board.index(-12))
    )


def relocate(board, move):
    b = list(board)
    i, j = move
    b[i], b[j] = 0, b[i]
    return b


def reach(board, known, j, selector=min):
    """Possible (min) or rank-independent (max) sources attacking j."""
    b = list(board)
    for cell, ranks in known.items():
        if b[cell] < 0:
            b[cell] = -selector(ranks)
    return {a for a, k in moves(b, 1) if k == j}


def defenders(v, old, evidence):
    """After success the target was a mine. Keep it in the spent inventory."""
    j = old[1]
    e = copy(evidence)
    e.options = evidence.options.copy()
    e.options[e.at[j]] = frozenset({11})
    ranks = supported(e)
    after = relocate(v.board, old)
    return reach(after, ranks, j), reach(after, ranks, j, max)


@dataclass(frozen=True)
class Offer:
    attack: Action
    wait: Action
    possible: tuple[int, ...]
    certain: tuple[int, ...]
    exposed: tuple[int, ...]


def propose(actor, v, old):
    p.check(v)
    if not eligible(v.board, v.quiet, old):
        return None
    if old not in v.actions:
        raise ValueError("illegal direct attack")
    e = Evidence(v.history)
    g = Guard(v, e)
    i, j = old
    if g.forced or g.danger or g.probes or 11 not in g.known[j]:
        return None
    possible, certain = defenders(v, old, e)
    if not possible:
        return None
    options = {}
    for m in v.actions:
        a, k = m
        if (
            a != i
            or k >= 15
            or k in BASES
            or v.board[k]
            or m in g.hangs
            or m not in g.allowed
        ):
            continue
        b = relocate(v.board, m)
        if (k, j) in moves(b, 0):
            options[m] = reach(b, g.known, k)
    if not options:
        return None
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    best = max(options, key=lambda m: (not options[m], prior[m]))
    return Offer(
        old,
        best,
        tuple(sorted(possible)),
        tuple(sorted(certain)),
        tuple(sorted(options[best])),
    )


def accelerate(actor, v, wait):
    """Look for a missed chance to attack when the original decision is quiet."""
    p.check(v)
    if wait not in v.actions or v.board[wait[1]]:
        raise ValueError("expected a legal quiet move")
    attacks = [m for m in v.actions if eligible(v.board, v.quiet, m)]
    if not attacks:
        return None
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.forced or g.danger or g.probes:
        return None
    candidates = [m for m in attacks if m in g.allowed and 11 in g.known[m[1]]]
    if not candidates:
        return None
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    attack = max(candidates, key=prior.get)
    possible, certain = defenders(v, attack, e)
    exposed = reach(relocate(v.board, wait), g.known, wait[1])
    return Offer(
        attack,
        wait,
        tuple(sorted(possible)),
        tuple(sorted(certain)),
        tuple(sorted(exposed)),
    )


def features(actor, v, offer):
    """Relative strength and reply geometry, with no rollout results."""
    p.check(v)
    i, j = offer.attack
    k = offer.wait[1]
    e = Evidence(v.history)
    b = v.board
    known = supported(e)
    after = relocate(b, offer.attack)
    backup = {
        a for a, h in moves(after[:j] + [-13] + after[j + 1 :], 0) if h == j and a != j
    }
    last = v.history[-1][2]
    own = {a for a, _ in v.actions}
    mobile = {a for a, rs in known.items() if a not in BASES and min(rs) <= 10}
    waiting = relocate(b, offer.wait)
    threat = reach(waiting, known, k, max)
    prior = dict(zip(v.actions, p.neural_prior(actor, v), strict=True))
    ranks = actor.search.distribution(e, v.history).tolist()
    mine = {cell: ranks[ORIGINS.index(token)][10] for cell, token in e.at.items()}
    risk = reach(waiting, known, k if offer.wait[0] == i else i)
    remain = moves(waiting, 0)
    second = [
        a
        for a, target in remain
        if target == j and a != (k if offer.wait[0] == i else i)
    ]
    return [
        v.quiet / 70,
        min(len(v.history), 180) / 180,
        min(len(own), 10) / 10,
        min(len(mobile), 12) / 12,
        sum(b[a] == 1 for a in own) / 3,
        max(b[a] for a in own) / 10,
        sum(a < 15 for a in own) / 5,
        sum(a >= 45 for a in mobile) / 5,
        sum(a < 15 for a in mobile) / 5,
        int(known[j] == {11}),
        len(known[j]) / 12,
        int(j in (6, 8)),
        int(i < 15),
        int(k in CAMPS),
        int(i in CAMPS),
        int(i // 5 == j // 5),
        int(k // 5 == j // 5),
        int(k in (5, 9)),
        int(k // 5 == 0),
        len(offer.possible) / 5,
        len(offer.certain) / 5,
        int(bool(offer.certain)),
        int(len(offer.certain) == 1),
        int(last in offer.possible),
        int(last in offer.certain),
        int(any(b[a] == -13 and v.moved[a] for a in offer.possible)),
        sum(a in CAMPS for a in offer.possible) / 3,
        sum(a < 10 for a in offer.possible) / 4,
        len(offer.exposed) / 5,
        int(bool(offer.exposed)),
        int(bool(threat)),
        len(backup) / 4,
        int(bool(backup)),
        max((b[a] for a in backup), default=0) / 10,
        int(any(a in CAMPS for a in backup)),
        int(b[b.index(12) - 5] == 11),
        int(last >= 45),
        int(v.history[-1][3] != 0),
        int(i == offer.wait[0]),
        b[offer.wait[0]] / 10,
        int(offer.wait[0] < 15),
        int(k < 15),
        int(k >= 45),
        int((k if i == offer.wait[0] else i, j) in remain),
        int(bool(second)),
        max((waiting[a] for a in second), default=0) / 10,
        len(risk) / 5,
        int(bool(risk)),
        prior[offer.wait],
        prior[offer.attack],
        mine[j],
        max((1 - mine[a] for a in offer.possible), default=0),
        sum(1 - mine[a] for a in offer.possible) / 5,
        int(any(a in entrances(b.index(12)) for a in mobile)),
    ]
