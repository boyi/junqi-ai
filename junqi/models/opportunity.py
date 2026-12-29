"""Estimate enemy ranks from movement, attacks and declined opportunities."""

from math import log1p

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.models.informed import COUNTS
from junqi.search.evidence import ORIGINS, RANKS
from junqi.search.sampling import opening, token_support

# Twelve feasibility bits, live bit, initial and final coordinates,
# mobility, history, then cumulative opportunities before earlier moves.
OBSERVED = 24
CONTACTS = 10
OPPORTUNITIES = CONTACTS + 2
WIDTH = OBSERVED + OPPORTUNITIES


def mask_inputs(x, *, ablate=False, omit_captures=False):
    """Zero only the requested feature channels in a fresh input tensor."""
    if ablate:
        x[:, :, OBSERVED:] = 0
    elif omit_captures:
        x[:, :, OBSERVED : OBSERVED + CONTACTS] = 0
    return x


def opportunities(v):
    """Pretend *all* enemy pieces are ordinary mobile officers. Count offers.

    A hypothetical contact is evidence, never a hard constraint. An unmoved
    piece could actually be a mine. Exclude the move the opponent did play.
    """
    board = opening(v)
    at = {x: x for x in ORIGINS}
    for cell in at:
        board[cell] = -2
    declined = {x: [0] * OPPORTUNITIES for x in ORIGINS}
    last = {}
    moved = set()
    for t, (away, i, j, result, *_) in enumerate(v.history):
        if away:
            for a, b in moves(board, 1):
                if (a, b) == (i, j):
                    continue
                row = declined[at[a]]
                if board[b]:
                    row[0] += 1
                    row[1] += b in moved
                    row[2] += b == v.history[t - 1][2] if t else 0
                    row[3] += a == i
                    row[4] += board[b] == 1
                    row[5] += 2 <= board[b] <= 5
                    row[6] += 6 <= board[b] <= 9
                    row[7] += board[b] == 10
                    row[8] += board[b] >= 11
                    row[9] += len(v.history) - t <= 8
                else:
                    row[10] += 1
                    row[11] += b in CAMPS
            token = at.pop(i)
            last[token] = t
            if result in (0, 1, 4):
                at[j] = token
        elif result in (1, 3, 4):
            del at[j]
        piece, board[i] = board[i], 0
        moved.discard(i)
        if result == 3:
            board[j] = 0
            moved.discard(j)
        elif result != 2:
            board[j] = piece
            moved.add(j)
    return at, last, declined


def features(v, ev):
    at, last, declined = opportunities(v)
    if at != ev.at:
        raise ValueError("track mismatch")
    support = token_support(ev)
    rows = []
    for t in ORIGINS:
        cell = ev.location.get(t)
        here = t if cell is None else cell
        rows.append(
            [float(r in support[t]) for r in RANKS]
            + [
                float(cell is not None),
                t // 5 / 5,
                abs(t % 5 - 2) / 2,
                here // 5 / 11,
                abs(here % 5 - 2) / 2,
                abs(here % 5 - t % 5) / 4,
                float(here in CAMPS),
                log1p(ev.steps[t]),
                log1p(ev.kills[t]),
                log1p(len(v.history) - last[t]) if t in last else 0.0,
                log1p(len(v.history)),
                v.quiet / 70,
            ]
            + [log1p(x) for x in declined[t]]
        )
    return rows


class RankNet(nn.Module):
    """Shared per-piece encoder, game context and inventory normalization."""

    def __init__(self, width=WIDTH):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 12))

    def forward(self, x):
        h = self.enc(x)
        context = h.mean(1, keepdim=True).expand_as(h)
        logits = self.head(torch.cat((h, context), -1))
        allowed = x[:, :, :12].bool()
        z = logits.masked_fill(~allowed, -float("inf")).softmax(-1)
        counts = x.new_tensor(COUNTS[1:])
        # Include dead tokens throughout; the sampler enforces exact inventory.
        for _ in range(4):
            z = z * (counts / z.sum(1, keepdim=True).clamp_min(1e-9))
            z = z / z.sum(-1, keepdim=True).clamp_min(1e-9)
        return z
