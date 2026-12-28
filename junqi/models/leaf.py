"""Value of a simulated leaf, with public traces attached to surviving pieces."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.outcome import WIDTH as GLOBAL
from junqi.models.outcome import army
from junqi.search.evidence import combat

STATIC = GLOBAL + 6 * 10
WIDTH = STATIC + 4 * 10 + 1


def traces(history):
    """Follow public movement and combat. Never read a player's private rank field."""
    steps, kills = [0] * 60, [0] * 60
    flags = [0, 0]
    last = -1
    for event in history:
        _, i, j, result = event[:4]
        last = -1
        if result == 2:
            kills[j] += 1
        elif result == 3:
            steps[j] = kills[j] = 0
        else:
            last = j
            steps[j] = steps[i] + 1
            kills[j] = kills[i] + int(result == 1)
        steps[i] = kills[i] = 0
        for side, flag in enumerate(event[-2:]):
            if flag >= 0:
                flags[side] = 1
    return steps, kills, last, flags


def side_features(board, turn, quiet, steps, kills, last, revealed):
    x = army(board, turn, quiet) + [0] * (WIDTH - GLOBAL)
    x[-1] = revealed
    flag = board.index(-12)
    # Count distinct victims once even when several pieces can attack.
    losses, bombs = set(), set()
    for i, j in moves(board, 1):
        if 0 < board[j] <= 10 and combat(-board[i], board[j]) in (1, 3):
            losses.add(j)
            if board[i] == -10:
                bombs.add(j)
    for i, r in enumerate(board):
        if not 1 <= r <= 10 or i in BASES:
            continue
        distance = abs(i % 5 - flag % 5) + abs(i // 5 - flag // 5)
        for k, value in enumerate(
            (
                i in losses,
                i in bombs,
                i in CAMPS,
                i == flag + 10,
                distance <= 2,
                i < 10,
                min(steps[i], 4),
                min(kills[i], 3),
                i in losses and kills[i] > 0,
                i == last,
            )
        ):
            x[GLOBAL + k * 10 + r - 1] += int(value)
    return x


def features(board, turn, quiet, history):
    steps, kills, last, flags = traces(history)
    return [
        side_features(board, turn, quiet, steps, kills, last, flags[0]),
        side_features(
            [-r for r in board[::-1]],
            1 - turn,
            quiet,
            steps[::-1],
            kills[::-1],
            59 - last if last >= 0 else -1,
            flags[1],
        ),
    ]


class Continuation(nn.Module):
    """One trunk per perspective. The win logit changes sign under a seat swap."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.embed = nn.Sequential(nn.Linear(WIDTH, 64), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU()
        )
        self.win = nn.Linear(32, 1, bias=False)
        self.loss = nn.Linear(32, 3)

    def forward(self, x):
        a, b = self.embed((x - self.mean) / self.scale).unbind(1)
        both = torch.stack((torch.cat((a, b), 1), torch.cat((b, a), 1)), 1)
        h = self.trunk(both)
        return self.win(h[:, 0] - h[:, 1]).flatten(), self.loss(h)


def restore(state):
    net = Continuation()
    if not isinstance(state, dict) or set(state) != set(net.state_dict()):
        raise ValueError("invalid continuation critic")
    for k, ref in net.state_dict().items():
        x = state[k]
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != ref.shape
            or x.dtype != ref.dtype
            or not torch.isfinite(x).all()
            or x.abs().max() > 1000
        ):
            raise ValueError("invalid continuation weights")
    if state["scale"].min() < 0.01:
        raise ValueError("invalid continuation scale")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)
