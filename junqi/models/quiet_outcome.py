"""Loss, uninterrupted draw, draw after another fight, or win from one player's view."""

from collections import Counter

import torch
from torch import nn

from junqi.envs.game import BASES
from junqi.models import position_value
from junqi.search.guard import after
from junqi.search.paired_reply import check

WIDTH = position_value.WIDTH + 20
SEEDS = (15111, 15112, 15113, 15114)
MARGIN = 0.03


def vector(board, history, quiet):
    """Just after our move. The next player has not yet responded."""
    if any(x < 0 and x not in (-12, -13) for x in board):
        raise ValueError("unmasked board")
    if not history or history[-1][0] or not 0 <= quiet < 70:
        raise ValueError("expected nonterminal own afterstate")
    result = position_value.features(board, history, quiet)
    # Include earlier quiet spells and the diversity of movers in this one.
    spell = longest = 0
    for e in history:
        spell = 0 if e[3] else spell + 1
        longest = max(longest, spell)
    if spell != quiet:
        raise ValueError("wrong quiet clock")
    result.extend([longest, quiet >= 10, quiet >= 30, quiet >= 55])
    for side in (0, 1):
        cells = [
            i
            for i, x in enumerate(board)
            if (x < 0 if side else 1 <= x <= 10) and i not in BASES
        ]
        trail = [
            (i, j)
            for p, i, j, *_ in history[len(history) - min(quiet, 16) :]
            if p == side
        ]
        counts = Counter(trail)
        result.extend(
            [
                len({j for _, j in trail}),
                len(counts),
                max(counts.values(), default=0),
                sum((j, i) in counts for i, j in counts),
                sum(i % 5 in (0, 4) for i in cells),
                sum(i // 5 in (1, 5, 6, 10) for i in cells),
                sum((59 - i if side else i) < 15 for i in cells),
                sum((59 - i if side else i) >= 45 for i in cells),
            ]
        )
    if len(result) != WIDTH:
        raise ValueError("feature width")
    return tuple(result)


def direct(v, move):
    check(v)
    i, j = move
    if move not in v.actions or v.board[j] or v.quiet >= 69:
        raise ValueError("expected quiet candidate")
    h = v.history + ((0, i, j, 0, v.board[i], -1, -1),)
    return vector(after(list(v.board), i, j), h, v.quiet + 1)


class Net(nn.Module):
    def __init__(self, classes=4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.body = nn.Sequential(
            nn.Linear(WIDTH, 64),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(32, classes),
        )

    def forward(self, x):
        return self.body(((x - self.mean) / self.scale).clamp(-5, 5))


@torch.no_grad()
def predict(nets, rows):
    x = torch.as_tensor(rows, dtype=torch.float32)
    if not nets or x.ndim != 2 or x.shape[1] != WIDTH or any(n.training for n in nets):
        raise ValueError("invalid inference inputs")
    p = torch.stack([n(x).softmax(-1) for n in nets]).mean(0)
    return torch.stack((p[:, 0], p[:, 1:-1].sum(1), p[:, -1]), dim=1)


def restore(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for params in raw:
        net = Net(params["body.6.bias"].numel())
        net.load_state_dict(params)
        nets.append(net.eval())
    if len(nets) != len(SEEDS):
        raise ValueError("incomplete ensemble")
    return nets
