"""Colour-symmetric outcome critic. Evaluate only training or simulated armies."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.evidence import combat

# 11 live counts, 10 advanced counts and 10 counts of pieces in contact.
# The remaining terms measure movement, attack quality and paths to the flags.
WIDTH = 52


def army(board, turn, quiet):
    """One army at the bottom, with the opposing flag at 1 or 3."""
    flag = board.index(-12)
    gate = {flag - 1, flag + 1, flag + 5}
    own = board.index(12)
    safe = {own - 1, own + 1, own - 5}
    x = [0] * WIDTH
    x[31] = int(turn == 0)
    x[32] = quiet
    for i, r in enumerate(board):
        if not 1 <= r <= 11 or i in BASES:
            continue
        x[r - 1] += 1
        if r <= 10:
            x[11 + r - 1] += i < 30
            x[33] += i in CAMPS
            x[34] += i < 15
            x[35] += i in gate
            x[36] += i in safe
            x[37] += i < 30 and i in CAMPS
        else:
            x[38] += i in safe
    contact = set()
    free = set()
    for i, j in moves(board, 0):
        r = board[i]
        free.add(i)
        x[39] += 1
        x[40] += j in gate
        x[41] += j in safe
        x[42] += j < 15
        if board[j] >= 0:
            continue
        contact.add(i)
        d = -board[j]
        result = combat(r, d)
        x[43] += result == 4
        x[44] += result == 1
        x[45] += result == 3
        x[46] += d == 11 and r == 1
        x[47] += d == 11 and 7 <= r <= 9
        x[48] += 7 <= d <= 9 and result in (1, 3)
        x[49] += j in gate and result in (1, 3)
        x[50] += j in safe and result in (1, 3)
    for i in contact:
        x[21 + board[i] - 1] += 1
    x[51] = len(free)
    return x


def features(board, turn, quiet):
    return [army(board, turn, quiet), army([-r for r in board[::-1]], 1 - turn, quiet)]


class Outcome(nn.Module):
    """Shared network with exact antisymmetry under a seat rotation."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = nn.Sequential(
            nn.Linear(WIDTH * 2, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1, bias=False),
        )

    def forward(self, x):
        x = (x - self.mean) / self.scale
        a, b = x.unbind(1)
        ab = torch.cat((a, b), 1)
        ba = torch.cat((b, a), 1)
        y, z = self.net(torch.cat((ab, ba))).flatten().chunk(2)
        return y - z


def restore(state):
    net = Outcome()
    if not isinstance(state, dict) or set(state) != set(net.state_dict()):
        raise ValueError("invalid outcome state")
    for key, ref in net.state_dict().items():
        x = state[key]
        if x.shape != ref.shape or not torch.isfinite(x).all() or x.abs().max() > 1000:
            raise ValueError("invalid outcome parameters")
    if state["scale"].min() < 0.01:
        raise ValueError("invalid outcome scale")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)
