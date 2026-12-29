"""Predict which enemy token will trade with an advancing bomb, or no contact."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import after
from junqi.search.sampling import supported

LIMIT = 24
WIDTH = 38
TYPES = 4


def targets(v, move):
    """Potential targets on the *next* turn if neither side changes the lines."""
    i, j = move
    if len(v.history) >= LIMIT or v.board[i] != 10 or v.board[j] or j in CAMPS | BASES:
        return set()
    return {
        y for x, y in moves(after(list(v.board), i, j), 0) if x == j and v.board[y] < 0
    }


def reaches(v, move, known, rank):
    b = list(v.board)
    for pos, options in known.items():
        b[pos] = -rank(options)
    return {x for x, y in moves(after(b, *move), 1) if y == move[1]}


@torch.no_grad()
def features(search, v, move):
    """Every row identifies an enemy token by its starting square, even when dead."""
    aim = targets(v, move)
    if not aim:
        raise ValueError("expected an exposed bomb with a target")
    ev = Evidence(v.history, stable_sampling=True)
    pred = posterior(search, v, ev, search.distribution(ev, v.history)).tolist()
    known = supported(ev)
    possible = reaches(v, move, known, min)
    certain = reaches(v, move, known, max)
    i, j = move
    rows = []
    for origin, rank in zip(ORIGINS, pred, strict=True):
        x = ev.location.get(origin)
        if x is None:
            rows.append([0.0] * WIDTH)
            continue
        cells = known[x]
        rows.append(
            [
                1.0,
                x in aim,
                x in possible,
                x in certain,
                x // 5 / 11,
                abs(x % 5 - 2) / 2,
                origin // 5 / 5,
                abs(origin % 5 - 2) / 2,
                min(4, ev.steps[origin]) / 4,
                min(3, ev.kills[origin]) / 3,
                x // 5 == j // 5,
                x % 5 == j % 5,
                abs(j // 5 - x // 5) / 11,
                abs(j % 5 - x % 5) / 4,
                i in CAMPS,
                i // 5 / 11,
                j // 5 / 11,
                abs(j % 5 - 2) / 2,
                abs(i // 5 - j // 5) / 11,
                len(v.history) / LIMIT,
                len(aim) / 8,
                len(possible) / 8,
                min(cells) / 12,
                max(cells) / 12,
                sum(rank[:4]),
                sum(rank[6:9]),
                *rank,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


class Contact(nn.Module):
    """Compete over 25 token × 4 outcome logits and one shared no-exchange logit."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.trade = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, TYPES))
        self.hold = nn.Linear(24, 1)

    def forward(self, x):
        live = x[:, :, 0].bool()
        h = self.embed(x)
        pool = h.masked_fill(~live[:, :, None], -torch.inf).amax(1)
        logits = self.trade(torch.cat((h, pool[:, None].expand_as(h)), dim=-1))
        logits = logits.masked_fill(~live[:, :, None], -torch.inf)
        # The opponent cannot initiate a trade unless that token can reach us.
        logits[:, :, 0] = logits[:, :, 0].masked_fill(x[:, :, 2] == 0, -torch.inf)
        return torch.cat((self.hold(pool), logits.flatten(1)), dim=1)


def outcomes(logits):
    p = logits.softmax(-1)
    trade = p[:, 1:].reshape(-1, len(ORIGINS), TYPES).sum(1)
    return torch.cat((p[:, :1], trade), dim=1)
