"""Avoid offering an officer when the only close outcome is an equal trade."""

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS
from junqi.search import attack_cost, proven_rescue, pursuit, regroup
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check


def exposed(board, m):
    i, j = m
    return 5 <= board[i] <= 8 and not board[j] and j not in CAMPS


def intruders(g, m):
    """All possible ranks at x tie or win. No reply covers any outright win."""
    if not exposed(g.possible, m):
        return set()
    b = after(g.possible, *m)
    j = m[1]
    rank = b[j]
    result = set()
    for x, y in moves(b, 1):
        if y != j:
            continue
        ranks = g.known[x]
        if min(ranks) != rank or not rank < max(ranks) <= 9:
            continue
        lowest = min(r for r in ranks if r > rank)
        if uncovered(b, x, j, lowest):
            result.add(x)
    return result


def veto(v, m):
    check(v)
    if not m or not exposed(v.board, m):
        return False
    return bool(intruders(Guard(v, Evidence(v.history)), m))


class Careful(regroup.Player):
    def first(self, v, q):
        move = super().first(v, q)
        return None if veto(v, move) else move

    def retry(self, watch, v, m):
        move = super().retry(watch, v, m)
        return None if veto(v, move) else move


def shelter(v, old, g):
    """Move the same piece. Exclude even a possible capture at its new cell."""
    if v.quiet >= 60 or g.forced or g.danger or g.probes or not intruders(g, old):
        return set()
    routes = [
        a
        for a in v.actions
        if a[0] == old[0]
        and a != old
        and not v.board[a[1]]
        and a in g.allowed
        and not conceded(g, a)
        # counters enumerates attacks on the resulting board, then identifies
        # each victim by its pre-move square via attack_cost.origin.
        and all(origin != a[0] for _, origin in attack_cost.counters(g, a))
    ]
    return pursuit.screen(v, old, routes, require_three=True) if routes else set()


class Shelter(proven_rescue.Player):
    """A separate experiment on the unmodified 140 move, without a delayed plan."""

    def change(self, v, m):
        check(v)
        if not exposed(v.board, m):
            return
        safe = shelter(v, m, Guard(v, Evidence(v.history)))
        if safe:
            prior = dict(zip(v.actions, neural_prior(self.actor, v), strict=True))
            return min(safe, key=lambda a: (-prior[a], a))


def uncovered(b, x, j, least):
    reply = after(b, x, j)
    return not any(z == j and reply[u] >= least for u, z in moves(reply, 0))


def linked(g, m, a):
    """Would one of the same attackers retain that threat on an equal officer?"""
    xs = intruders(g, m)
    b = after(g.possible, *a)
    rank = g.possible[m[0]]
    return {
        (x, j)
        for x, j in moves(b, 1)
        if x in xs
        and j != a[1]
        and b[j] == rank
        and uncovered(b, x, j, min(r for r in g.known[x] if r > rank))
    }


class LinkedOnly(Shelter):
    """Isolate this subgroup against 140. No intervention elsewhere."""

    def change(self, v, m):
        a = super().change(v, m)
        if a and linked(Guard(v, Evidence(v.history)), m, a):
            return a
