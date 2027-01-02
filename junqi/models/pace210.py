"""Static routes, evaluated separately for both armies from one player's evidence."""

from functools import lru_cache

import numpy as np
import torch

from junqi._engine import moves
from junqi.models import battle202, delta209
from junqi.search.evidence import combat
from junqi.search.paired_reply import check

# A stationary screen: occupied cells continue blocking longer rail moves, even
# when a route would have vacated them. This estimate is not a forced line.
WIN = np.array(
    [[combat(r, t) == 1 for t in range(1, 13)] for r in range(1, 11)],
    dtype=np.float64,
)
DISCOUNT = 0.75
HORIZON = 4


@lru_cache(128)
def edges(occupied):
    """Group destinations by source for the rank-wise max reduction."""
    board = [-2 if t else 0 for t in occupied]
    result = []
    for rank in (1, 2):
        starts, cells = [], []
        for i in range(60):
            other, board[i] = board[i], rank
            starts.append(len(cells))
            # Sentinel gives immobile sources and empty move sets score zero.
            cells.append(60)
            cells.extend(j for _, j in moves(board, 0))
            board[i] = other
        result.append((np.array(starts), np.array(cells)))
    return result


def reach(graph, survival, flag):
    """Best discounted access to this flag in 1..4 moves by a single piece.

    Each path multiplies estimated chances of winning its intervening contacts.
    Marginals are treated as independent. The flag itself is always capturable.
    """
    scores = np.zeros((10, 61))
    scores[:, flag] = 1
    levels = []
    for _ in range(HORIZON):
        best = np.zeros((10, 60))
        for (starts, cells), ranks in zip(
            graph, (slice(0, 1), slice(1, 10)), strict=True
        ):
            best[ranks] = np.maximum.reduceat(scores[ranks][:, cells], starts, axis=1)
        levels.append(best)
        scores[:, :60] = best * survival * DISCOUNT
    return levels


def weights(board, rows):
    own = np.zeros((12, 60))
    other = np.zeros_like(own)
    for i, r in enumerate(board):
        if r > 0:
            own[r - 1, i] = 1
        elif r < 0:
            for t, p in rows[i].items():
                other[t - 1, i] = p
    return own, other


def runners(graph, empty, team, opponent):
    survival = WIN @ opponent + empty
    flags = opponent[11]
    total = flags.sum()
    if total <= 0:
        raise ValueError("missing flag")
    value = np.zeros((HORIZON, 60))
    # Condition the goal square, then average over possible flag locations.
    for flag in np.flatnonzero(flags):
        levels = np.array(reach(graph, survival, flag))
        value += (levels * team[:10]).sum(axis=1) * (flags[flag] / total)
    return value


def describe(board, rows):
    graph = edges(tuple(bool(x) for x in board))
    own, other = weights(board, rows)
    empty = np.equal(board, 0)
    values = []
    for team, foes in ((own, other), (other, own)):
        lines = runners(graph, empty, team, foes)
        best = np.maximum.accumulate(lines, axis=0)
        first = best.max(axis=1)
        second = np.sort(best, axis=1)[:, -2]
        values.extend([*first, *second, *best.sum(axis=1)])
    return np.array(values)


def alternatives(board, rows, move):
    """Position and posterior of the contacted piece after each public result."""
    i, j = move
    rank = board[i]
    after = list(board)
    after[i] = 0
    if not board[j]:
        after[j] = rank
        yield 1.0, after, rows
        return
    groups = {1: {}, 2: {}, 3: {}}
    for r, p in rows[j].items():
        groups[combat(rank, r)][r] = p
    for result, mass in groups.items():
        prob = sum(mass.values())
        if prob:
            b = after.copy()
            if result == 2:
                next_rows = rows | {j: {r: p / prob for r, p in mass.items()}}
            else:
                next_rows = rows.copy()
                del next_rows[j]
                b[j] = rank if result == 1 else 0
            yield prob, b, next_rows


def profile(v, rows, m):
    return sum(p * describe(b, r) for p, b, r in alternatives(v.board, rows, m))


@torch.no_grad()
def timing(actor, pair):
    v, hit, quiet = pair.view, pair.hit, pair.quiet
    check(v)
    if (
        hit not in v.actions
        or quiet not in v.actions
        or v.board[hit[1]] != -13
        or hit[1] != v.history[-1][2]
        or v.board[quiet[1]]
    ):
        raise ValueError("invalid response pair")
    _, rows = battle202.beliefs(actor.search, v)
    a, b = [profile(v, rows, m) for m in (hit, quiet)]
    return np.concatenate((a, b, a - b))


WIDTH = delta209.WIDTH + 72


def encode(actor, pair):
    return np.concatenate((delta209.encode(actor, pair), timing(actor, pair)))
