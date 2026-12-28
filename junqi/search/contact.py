"""Recheck early contacts after 047, keeping its defence and minefield decisions."""

import torch

from junqi._engine import counterattacks, moves
from junqi.models.contact import LIMIT, encode
from junqi.search.advantage import shortlist, skips_capture
from junqi.search.balanced import sample
from junqi.search.evidence import combat
from junqi.search.horizon import compare


def pair(v, guard, dist):
    if len(v.history) >= LIMIT:
        return None
    actions = shortlist(v, guard, dist)
    if not actions or skips_capture(v, guard, actions):
        return None
    for i, j in actions:
        if v.board[j] == -13 and 7 <= v.board[i] <= 10 and len(guard.known[j]) > 1:
            return actions
    return None


def material(v, ev, rows, actions, cost):
    # One recovery per observation, not one per hidden rank.
    worlds = list(sample(v, ev, rows, tag="contact-exchange", count=32))
    scores = counterattacks(v.board, worlds, actions, cost)
    return [gain - risk for gain, _, risk in scores]


def exposed(board, move):
    """A surviving senior can be taken by a bomb on the very next ply."""
    i, j = move
    if not 7 <= board[i] <= 9 or (board[j] and combat(board[i], -board[j]) != 1):
        return False
    after = list(board)
    after[i], after[j] = 0, board[i]
    return any(dst == j and after[src] == -10 for src, dst in moves(after, 1))


def risk_increases(v, ev, pred, rows, actions):
    if not 7 <= v.board[actions[1][0]] <= 9:
        return False
    for weights in (pred, rows):
        worlds = list(sample(v, ev, weights, tag="reply-risk", count=128))
        before, after = [sum(exposed(b, a) for b in worlds) for a in actions]
        if after <= before:
            return False
    return True


@torch.no_grad()
def reconsider(actor, v, ev, guard, pred, dist):
    actions = pair(v, guard, dist)
    if actions is None:
        return dist
    search = actor.search
    x = torch.tensor(encode(v, ev, pred), dtype=torch.float32)
    rows = search.contact(x).tolist()
    a, b = material(v, ev, rows, actions, search.material)
    if b <= a:
        return dist
    for tag in ("contact", "contact-check"):
        delta = compare(actor, v, ev, rows, actions, tag)
        if delta is None or delta <= 0:
            return dist
    if search.protect_contact and risk_increases(v, ev, pred, rows, actions):
        return dist
    result = list(dist)
    i, j = map(v.actions.index, actions)
    result[i], result[j] = result[j], result[i]
    return result
