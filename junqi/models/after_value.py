"""Predict full-search outcomes from the acting side's observation just after a move."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import Evidence, combat, turns
from junqi.search.guard import entrances
from junqi.search.sampling import supported


def encode(board, history, quiet):
    """The next turn belongs to the opponent. No true enemy ranks or moves."""
    if any(r < 0 and r not in (-13, -12) for r in board):
        raise ValueError("unmasked board")
    if not history or history[-1][0] or not 0 <= quiet < 70:
        raise ValueError("expected an own nonterminal afterstate")
    ev = Evidence(history)
    known = supported(ev)
    if set(known) != {i for i, r in enumerate(board) if r < 0}:
        raise ValueError("positions disagree with history")
    flag = board.index(12)
    home = entrances(flag)
    hqs = {i for i in (1, 3) if 12 in known.get(i, ())}
    away = set().union(*(entrances(i) for i in hqs))
    own = {i: r for i, r in enumerate(board) if 1 <= r <= 10 and i not in BASES}
    foes = {i: s for i, s in known.items() if i not in BASES and min(s) <= 10}
    occupied = {i for i, r in enumerate(board) if r}
    possible = list(board)
    for i, ranks in known.items():
        possible[i] = -min(ranks)
    us = moves(possible, 0)
    them = moves(possible, 1)
    targets = [j for _, j in us if j in known]
    take = [(board[i], known[j]) for i, j in us if j in known]
    threats = []
    for i, j in them:
        if board[j] <= 0:
            continue
        limit = 1 if turns(i, j, occupied) else 10
        outcomes = {combat(r, board[j]) if r <= limit else 0 for r in known[i]}
        threats.append((j, outcomes))
    _, src, dst, result, rank, *_ = history[-1]
    return [
        quiet,
        max(0, quiet - 50),
        len(history),
        len(hqs) == 1,
        -12 in board,
        len(own),
        len(foes),
        sum(max(s) <= 10 for s in foes.values()),
        sum(1 for i in foes if ev.steps[ev.at[i]]),
        max(own.values(), default=0),
        sum(own.values()),
        *(sum(r == k for r in own.values()) for k in range(1, 11)),
        sum(board[i] == 11 for i in home),
        sum(i in home for i in own),
        sum(i in away for i in own),
        sum(i in home for i in foes),
        sum(i in away for i in foes),
        sum(i in CAMPS for i in own),
        sum(i in CAMPS for i in foes),
        sum(i < 30 for i in own),
        sum(i >= 30 for i in foes),
        sum(i < 10 for i in own),
        sum(i >= 50 for i in foes),
        sum(min(s) >= 6 for s in foes.values()),
        sum(max(s) <= 3 for s in foes.values()),
        sum(s == {1} for s in foes.values()),
        sum(1 in s for s in foes.values()),
        sum(ev.kills[ev.at[i]] > 0 for i in foes),
        len(us),
        len(them),
        len({i for i, j in us}),
        len({i for i, j in them}),
        sum(j in away for i, j in us),
        sum(j in home for i, j in them),
        sum(j in hqs for j in targets),
        sum(j == flag for j, s in threats),
        len(take),
        sum(all(combat(r, k) != 2 for k in s) for r, s in take),
        sum(11 in s and r == 1 for r, s in take),
        len(threats),
        sum(1 in s for j, s in threats),
        sum(s == {1} for j, s in threats),
        sum(j == dst and 1 in s for j, s in threats),
        sum(j in home and 1 in s for j, s in threats),
        sum(j in home and 11 == board[j] and 1 in s for j, s in threats),
        src in CAMPS,
        dst in CAMPS,
        rank,
        rank == 1,
        result == 1,
        result == 2,
        result == 3,
    ]


class AfterValue(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.body = nn.Sequential(
            nn.Linear(width, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 3),
        )

    def forward(self, x):
        return self.body(((x - self.mean) / self.scale).clamp(-6, 6))

    def score(self, x):
        p = self(x).softmax(-1)
        return p[..., 2] + 0.5 * p[..., 1]
