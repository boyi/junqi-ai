"""Estimate one commander across the opponent's original 25 tokens."""

from math import log1p
from typing import NamedTuple

import torch

from junqi.envs.game import CAMPS
from junqi.models.survivor import evidence
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import token_support
from junqi.search.tracks import trace

INDEX = {t: k for k, t in enumerate(ORIGINS)}
WIDTH = 34


class Position(NamedTuple):
    rows: torch.Tensor
    target: int
    base: float


def trajectory(v):
    # A token can win a fight while standing still. Count those separately
    # from moving pieces, which can give away more about their identity.
    paths = [[] for _ in ORIGINS]
    held = [[] for _ in ORIGINS]
    for ply, (tag, i, j, kind, rank, *_) in enumerate(trace(v.history)):
        if kind >= 5:
            paths[tag - 1].append((ply, i, j, rank))
        elif kind == 2:
            held[tag - 1].append(rank)
    return paths, held


def tracks(v, ev, support, raw):
    paths, held = trajectory(v)
    threats = {cell: [] for cell in ev.at}
    for i, j in v.actions:
        if j in threats:
            threats[j].append(v.board[i])
    data = []
    for k, (t, moves, wins, p) in enumerate(
        zip(ORIGINS, paths, held, raw, strict=True)
    ):
        r = support[t]
        cell = ev.location.get(t)
        loc = t if cell is None else cell
        attacks = threats.get(cell, [])
        travel = [j // 5 - i // 5 for _, i, j, _ in moves]
        captures = [a for _, _, _, a in moves if a]
        end = len(v.history)
        start = moves[0][0] if moves else end
        last = moves[-1][0] if moves else -1
        row = [
            float(9 in r),
            p[8],
            p[7],
            p[6],
            p[9],
            min(r) / 12,
            len(r) / 12,
            float(10 in r),
            float(cell is not None),
            t // 5 / 5,
            abs(t % 5 - 2) / 2,
            loc // 5 / 11,
            abs(loc % 5 - 2) / 2,
            float(loc in CAMPS),
            log1p(end) / 5,
            log1p(start) / 5,
            log1p(end - last) / 5,
            float(last == end - 1 and bool(moves)),
            log1p(len(moves)),
            log1p(len(captures)),
            log1p(len(wins)),
            max(captures, default=0) / 10,
            max(wins, default=0) / 10,
            max(travel, default=0) / 10,
            min(travel, default=0) / 10,
            sum(b in CAMPS for _, _, b, _ in moves) / max(1, len(moves)),
            sum(step > 0 for step in travel) / max(1, len(moves)),
            sum(step < 0 for step in travel) / max(1, len(moves)),
            sum(end - ply <= 8 for ply, *_ in moves) / 4,
            float(bool(attacks)),
            float(10 in attacks),
            float(9 in attacks),
            max(attacks, default=0) / 10,
            min(attacks, default=0) / 10,
        ]
        if len(row) != WIDTH or ev.steps[t] != len(paths[k]):
            raise ValueError("invalid public track")
        data.append(row)
    return torch.tensor(data, dtype=torch.float32)


@torch.no_grad()
def encode(actor, v, j):
    check(v)
    if not 0 <= j < 60 or v.board[j] != -13 or not v.moved[j]:
        raise ValueError("expected a moved unknown")
    e = Evidence(v.history, stable_sampling=True)
    t = e.at[j]
    if 9 not in e.options[t]:
        return
    support = token_support(e)
    if 9 not in support[t] or len(support[t]) <= 1:
        return
    raw = evidence(actor, v, e).tolist()
    k = INDEX[t]
    # Match 099's per-target estimate, including support normalization.
    p = [max(raw[k][r - 1], 1e-7) for r in sorted(support[t])]
    base = max(raw[k][8], 1e-7) / sum(p)
    return Position(tracks(v, e, support, raw), k, base)
