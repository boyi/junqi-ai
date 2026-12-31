"""Compare spending a bomb now with a legal move that keeps it."""

from typing import NamedTuple

from junqi.agents.inference import neural_prior
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices


class Pair(NamedTuple):
    bomb: tuple[int, int]
    keep: tuple[int, int]


def target(v, old):
    """Cheap public filter. No contact result from the proposed move is used."""
    i, j = old
    if v.board[i] == 10 and v.board[j] == -13 and v.moved[j]:
        return j
    if v.history and v.history[-1][0] and v.history[-1][3] == 1:
        cell = v.history[-1][2]
        if v.board[cell] == -13 and (not v.board[j] or j == cell):
            return cell


def offer(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    cell = target(v, old)
    if cell is None or v.quiet >= 60:
        return
    shots = sorted(m for m in v.actions if m[1] == cell and v.board[m[0]] == 10)
    if not shots:
        return
    d = Defence(v)
    g = d.guard
    if g.wins or g.mates or g.forced or g.danger:
        return
    safe = choices(v, guard=g) - g.hangs - g.losses - g.waste
    if old not in safe:
        return
    if old in shots:
        prior = neural_prior(actor, v)
        options = [
            m
            for m in v.actions
            if m in safe and v.board[m[0]] != 10 and (not v.board[m[1]] or m[1] == cell)
        ]
        options.sort(key=lambda m: -prior[v.actions.index(m)])
        for m in options[:4]:
            if d.check([m], 3, True):
                return Pair(old, m)
    else:
        for m in shots:
            if m in safe and d.check([m], 3, True):
                return Pair(m, old)
