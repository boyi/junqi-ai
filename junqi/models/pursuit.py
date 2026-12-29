"""A common two-turn race to a publicly revealed flag."""

import torch

from junqi._engine import moves
from junqi.models.opportunity import WIDTH, RankNet, features
from junqi.search.blockade import feasible
from junqi.search.evidence import ORIGINS, RANKS, combat
from junqi.search.guard import entrances


def routes(v):
    if -12 not in v.board or v.quiet >= 68:
        return []
    flag = v.board.index(-12)
    if any(j == flag for _, j in v.actions):
        return []
    near = entrances(flag)
    return [(i, j) for i, j in v.actions if j in near and v.board[i] != 10]


def conditions(v, ev, move):
    """Rank constraints for entering, surviving any reply and taking this flag.

    This tests one fixed plan, including a win by blockade on successful
    entry. A sacrifice winning by blockade is a different plan.
    """
    if move not in routes(v):
        raise ValueError("expected a route to a visible flag")
    i, j = move
    rank = v.board[i]
    allowed = {}
    if j in ev.at:
        allowed[ev.at[j]] = {r for r in RANKS if combat(rank, r) == 1}
    for limit in (1, 10):
        probe = [(-1 if limit == 1 else -2) if x < 0 else x for x in v.board]
        probe[i], probe[j] = 0, rank
        for a, b in moves(probe, 1):
            if b != j and probe[b] != 12:
                continue
            allowed.setdefault(ev.at[a], set(RANKS)).difference_update(
                r for r in range(1, limit + 1) if b != j or combat(r, rank) != 2
            )
    return allowed


def possible(ev, allowed):
    return feasible({t: s & allowed.get(t, s) for t, s in ev.options.items()})


def encode(ev, v):
    flag = v.board.index(-12)

    def offsets(t):
        cell = ev.location.get(t, t)
        return [
            abs(t % 5 - flag) / 3,
            abs(cell % 5 - flag) / 3,
            float(t in entrances(flag)),
            float(t % 5 in (0, 4)),
        ]

    return [row + offsets(t) for t, row in zip(ORIGINS, features(v, ev), strict=True)]


def mask(allowed):
    return [
        [int(r in allowed[t]) for r in RANKS] if t in allowed else [1] * 12
        for t in ORIGINS
    ]


def network():
    return RankNet(WIDTH + 4)


def estimate(distribution, queries):
    """A factorized estimate, not a certificate of joint feasibility."""
    return (distribution * queries).sum(-1).clamp(0, 1).prod(-1)


@torch.no_grad()
def probabilities(model, v, ev, actions):
    queries = [conditions(v, ev, m) for m in actions]
    posterior = model(torch.tensor([encode(ev, v)], dtype=torch.float32))
    scores = estimate(posterior, torch.tensor([mask(a) for a in queries])).tolist()
    return [s if possible(ev, a) else 0.0 for s, a in zip(scores, queries, strict=True)]
