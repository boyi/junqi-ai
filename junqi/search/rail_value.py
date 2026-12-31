"""Outcome value of a proposed action, from the mover's pre-action view."""

from dataclasses import dataclass

import torch
from torch import nn

from junqi.envs.game import BASES, CAMPS
from junqi.search.paired_reply import check


def position(v):
    """Rank, movement, last endpoints and quiet count. No outcomes from the next ply."""
    check(v)
    last = v.history[-1][1:3] if v.history else (-1, -1)
    return [
        (
            r if r >= 0 else r + 26,
            int(v.moved[i]),
            int(i == last[0]),
            int(i == last[1]),
            v.quiet,
        )
        for i, r in enumerate(v.board)
    ]


def action(v, m, defend):
    if m not in v.actions:
        raise ValueError("illegal move")
    return (*m, int(defend))


def mirror(x, a):
    """Flip whole positions together with both endpoints; preserve commitment."""
    b = a.clone()
    b[..., :2] += 4 - 2 * (b[..., :2] % 5)
    return x.unflatten(-2, (12, 5)).flip(-2).flatten(-3, -2), b


class Net(nn.Module):
    """Shared convolutional trunk. Read both endpoints and four board regions."""

    def __init__(self):
        super().__init__()
        fixed = [
            [
                i in CAMPS,
                i in BASES,
                i // 5 in (1, 5, 6, 10) or (i % 5 in (0, 4) and 5 <= i < 55),
                i // 5 / 11,
                abs(i % 5 - 2) / 2,
            ]
            for i in range(60)
        ]
        self.register_buffer("fixed", torch.tensor(fixed))
        self.rank = nn.Embedding(15, 5)
        self.conv = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(97, 48), nn.SiLU(), nn.Linear(48, 3))

    def forward(self, x, a):
        n = len(x)
        i = torch.arange(n, device=x.device)
        m = x.new_zeros((n, 60, 2))
        m[i, a[:, 0], 0] = 1
        m[i, a[:, 1], 1] = 1
        u = torch.cat(
            (
                self.rank(x[..., 0].long()),
                x[..., 1:4],
                x[..., 4:] / 70,
                self.fixed.expand(n, -1, -1),
                m,
            ),
            dim=-1,
        )
        z = self.conv(u.reshape(n, 12, 5, 16).permute(0, 3, 1, 2))
        z = z.permute(0, 2, 3, 1).reshape(n, 60, 16)
        regions = z.reshape(n, 4, 15, 16).mean(2)
        features = torch.cat(
            (z[i, a[:, 0]], z[i, a[:, 1]], regions.flatten(1), a[:, 2:]), dim=1
        )
        return self.head(features)


@dataclass
class Policy:
    net: Net
    commitment: bool = True

    @torch.no_grad()
    def values(self, v, old, move):
        x = torch.tensor([position(v)], dtype=torch.uint8).expand(2, -1, -1)
        a = torch.tensor([action(v, old, False), action(v, move, self.commitment)])
        y, b = mirror(x, a)
        logits = self.net(torch.cat((x, y)), torch.cat((a, b)))
        return logits[:, 0].sigmoid().reshape(2, 2).mean(0).tolist()

    def choose(self, c):
        old, new = self.values(c.root, c.old, c.move)
        return new > old
