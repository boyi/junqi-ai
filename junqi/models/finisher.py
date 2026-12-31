"""Rank attacking moves from public evidence. A score is never a certificate."""

import json
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import entrances
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


@lru_cache(None)
def distance(flag, engineer):
    adjacent = []
    for i in range(60):
        board = [0] * 60
        board[i] = 1 if engineer else 2
        adjacent.append({j for _, j in moves(board, 0)})
    d = [9] * 60
    d[flag] = 0
    for k in range(1, 9):
        for i in range(60):
            if d[i] == 9 and any(d[j] == k - 1 for j in adjacent[i]):
                d[i] = k
    return tuple(d)


def features(v, known):
    check(v)
    flag = v.board.index(-12)
    gates = entrances(flag)
    # Test mobility after a hypothetical successful capture. Rank uncertainty
    # and the chance of failing to survive are represented separately.
    board = list(v.board)
    for cell, rs in known.items():
        board[cell] = -min(rs)
    rows = []
    for i, j in v.actions:
        rank = board[i]
        d = distance(flag, rank == 1)
        target = known.get(j, ())
        outcomes = {combat(rank, x) for x in target}
        after = board.copy()
        after[j], after[i] = rank, 0
        replies = moves(after, 1)
        reach = {a for a, b in replies if b == j}
        counters = {combat(r, rank) for a in reach for r in known[a] if r <= 10}
        attack = moves(after, 0)
        path = [b for a, b in attack if a == j]
        row = [
            rank / 10,
            rank == 1,
            rank == 10,
            i in CAMPS,
            j in CAMPS,
            j in BASES,
            i // 5 / 11,
            j // 5 / 11,
            abs(j % 5 - flag) / 4,
            d[i] / 5,
            d[j] / 5,
            d[i] > d[j],
            j in gates,
            j == flag,
            bool(target),
            11 in target,
            10 in target,
            not outcomes or outcomes == {1},
            2 in outcomes,
            3 in outcomes,
            1 in outcomes,
            flag in path,
            any(b == flag for _, b in attack),
            any(b in gates for b in path),
            len(path) / 18,
            len(reach) / 4,
            1 in counters,
            3 in counters,
            any(b == v.board.index(12) for _, b in replies),
            sum(b in gates for _, b in replies) / 5,
            sum(after[b] < 0 for b in gates) / 3,
            sum(after[b] > 0 for b in gates) / 3,
            len(known) / 12,
            v.quiet / 70,
        ]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


def network():
    return nn.Sequential(
        nn.Linear(34, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
    )


def load(path):
    model = network()
    if Path(path).suffix == ".json":
        weights = {
            name: torch.tensor(values, dtype=torch.float32)
            for name, values in json.loads(Path(path).read_text()).items()
        }
    else:
        weights = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(weights)
    return model.eval()


@torch.no_grad()
def order(model, v, known=None):
    if known is None:
        known = supported(Evidence(v.history))
    logits = model(features(v, known)).flatten().tolist()
    return sorted(v.actions, key=lambda m: (-logits[v.actions.index(m)], m))
