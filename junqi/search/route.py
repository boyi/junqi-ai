"""Recover a two-turn camp plan from private setup and public history alone."""

from junqi._engine import moves
from junqi.envs.game import CAMPS, reconstruct
from junqi.search.clearance import opens_route
from junqi.search.contest import allowed, assess
from junqi.search.guard import after
from junqi.search.rescue import Defence
from junqi.search.sampling import opening


def detour(v, first):
    """Can the commander free a route and still cover the contested cell?"""
    i, j = first
    if (
        v.board[i] != 9
        or j >= 10
        or j in (1, 3)
        or v.board[j] != -13
        or v.moved[j]
        or any(b == j and v.board[a] == 1 for a, b in v.actions)
    ):
        return None
    for m in sorted(v.actions):
        if m[0] != i or not opens_route(v.board, m, j):
            continue
        if (m[1], j) not in moves(after(list(v.board), *m), 0):
            continue
        if allowed(v, Defence(v).guard, first, m):
            return m
    return None


def follow(search, v, camp, target, proposed):
    """Only intervene if the current policy still wants the same attack."""
    if proposed != (camp, target):
        return None
    return assess(search, v, proposed)


def previous(v):
    """Undo one pair of public moves without consulting either hidden army."""
    events = [(*e[:4], *e[5:]) for e in v.history[:-2]]
    return reconstruct(opening(v), 0, v.history[0][0], events)


def recommendation(v, first, search, incumbent):
    i, j = first
    if v.board[i] != 9 or j >= 10 or j in (1, 3) or v.board[j] != -13 or v.moved[j]:
        return None
    if i in CAMPS and len(v.history) >= 2:
        own = v.history[-2]
        if own[0] == 0 and own[2:5] == (i, 0, 9):
            info = follow(search, v, i, j, first)
            if info is not None:
                past = previous(v)
                direct = (own[1], j)
                if (
                    direct in past.actions
                    and detour(past, direct) == (own[1], i)
                    and incumbent(past) == direct
                ):
                    return info.move
    return detour(v, first)


def reconsider(search, actor, v, scores):
    from junqi.agents.inference import neural_prior

    def incumbent(past):
        # Disable this final check, keeping the original rescue search.
        weights = search.before_route(actor, past, neural_prior(actor, past), True)
        top = max(weights)
        return past.actions[weights.index(top)] if weights.count(top) == 1 else None

    top = max(scores)
    if scores.count(top) != 1:
        return scores
    chosen = v.actions[scores.index(top)]
    move = recommendation(v, chosen, search, incumbent)
    if move is None:
        return scores
    return [float(a == move) for a in v.actions]
