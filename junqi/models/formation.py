"""Evidence about the ten original enemy rear tokens, in the observer's frame."""

from math import log1p

import torch
from torch import nn

from junqi._engine import moves
from junqi.search.evidence import ORIGINS, RANKS
from junqi.search.joint import LAYOUTS, MINES, NEAR
from junqi.search.posterior import domains, layouts
from junqi.search.sampling import opening

STATIC = len(RANKS) + 2
WIDTH = STATIC + 9


def opportunities(v):
    """Count passed moves before each token moves or dies.

    Use hypothetical ordinary soldiers to test mobility. Only occupancy and
    our own ranks are known. Never exclude an identity on the basis of a pass.
    """
    board = opening(v)
    for i in ORIGINS:
        board[i] = -2
    active = set(range(10))
    totals = [[0] * (WIDTH - STATIC) for _ in range(10)]
    for away, i, j, result, *_ in v.history:
        if away:
            options = {a: [] for a in active}
            for a, b in moves(board, 1):
                if a in active:
                    options[a].append(board[b])
            for a, targets in options.items():
                if a == i:
                    continue
                row = totals[a]
                row[0] += 1
                row[1] += bool(targets)
                row[2] += len(targets)
                row[3] += bool(targets) and not result
                victims = [r for r in targets if r > 0]
                if victims:
                    row[4] += 1
                    row[5] += not result
                    row[6] += any(r <= 3 for r in victims)
                    row[7] += any(7 <= r <= 9 for r in victims)
                    row[8] += any(r == 10 for r in victims)
            active.discard(i)
        elif result and result != 2:
            active.discard(j)
        if result != 2:
            board[j] = 0 if result == 3 else board[i]
        board[i] = 0
    return totals


def features(v, ev):
    return [
        [float(r in ev.options[i]) for r in RANKS]
        + [float(i not in ev.location), float(bool(ev.steps[i]))]
        + [log1p(n) for n in counts]
        for i, counts in enumerate(opportunities(v))
    ]


# Canonicalize both possible flag sites to the left HQ. Each pattern gets
# its own score, including the number of mines adjacent to that flag.
MIRROR = [4, 3, 2, 1, 0, 9, 8, 7, 6, 5]
RIGHT = torch.tensor([f == 3 for f, *_ in LAYOUTS], dtype=torch.long)
SITES = torch.where(RIGHT[:, None].bool(), MINES[:, MIRROR], MINES)
BASIS = torch.cat((SITES, torch.eye(4)[NEAR.long()]), 1)


class Formation(nn.Module):
    def __init__(self, *, static=False):
        super().__init__()
        self.token = nn.Sequential(
            nn.Linear(STATIC if static else WIDTH, 16), nn.SiLU()
        )
        self.context = nn.Sequential(
            nn.Linear(160, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 14),
        )

    def forward(self, rows, allowed):
        h = self.token(rows[:, :, : self.token[0].in_features])
        both = torch.stack((h, h[:, MIRROR]), 1)
        z = self.context(both.flatten(2))
        scores = (z @ BASIS.T).gather(1, RIGHT.view(1, 1, -1).expand(len(h), 1, -1))
        return scores.squeeze(1).masked_fill(~allowed, -torch.inf)


def restore(state):
    if not isinstance(state, dict) or not isinstance(
        state.get("token.0.weight"), torch.Tensor
    ):
        raise TypeError("invalid formation model")
    net = Formation(static=state["token.0.weight"].shape == (16, STATIC))
    return restore_into(net, state)


def restore_into(net, state):
    if not isinstance(state, dict) or state.keys() != net.state_dict().keys():
        raise ValueError("invalid formation keys")
    for name, param in net.state_dict().items():
        x = state[name]
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != param.shape
            or x.dtype != param.dtype
            or not torch.isfinite(x).all()
            or x.abs().max() > 1000
        ):
            raise ValueError("invalid formation parameter")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def distribution(model, v, ev, *, encode=features):
    valid = torch.zeros((1, len(LAYOUTS)), dtype=torch.bool)
    valid[0, list(layouts(domains(ev)))] = True
    x = torch.tensor([encode(v, ev)], dtype=torch.float32)
    return model(x, valid)[0].double().softmax(0)
