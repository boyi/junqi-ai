"""Predict 140's next action from the side to move. No referee or player plans."""

from typing import NamedTuple

import torch
from torch import nn

from junqi.models.informed import PRIOR
from junqi.models.policy import encode, terrain
from junqi.search.paired_reply import check


class Batch(NamedTuple):
    features: torch.Tensor
    fast: torch.Tensor
    reply: torch.Tensor


LAND = terrain()


def recent(v):
    """Last opponent and own moves, in this player's coordinates."""
    check(v)
    return [(i, j, c, r) for _, i, j, c, r, *_ in v.history[-2:][::-1]] + [
        (-1, -1, 0, 0)
    ] * max(0, 2 - len(v.history))


def logp(x):
    return x.log_softmax(1).clamp_min(-12)


@torch.no_grad()
def inputs(actor, views):
    history = torch.tensor([recent(v) for v in views])
    d = encode(views, informed=True)
    first = actor(d)
    second = actor.search.replies(d)
    n, width = d.mask.shape
    rows = torch.arange(n)[:, None, None]
    cells = d.actions
    rank = d.state[rows, cells]
    moved = d.state[rows, cells + 60]
    # Indicate whether either endpoint coincides with the last two starts or
    # destinations. Each event also carries the result and our own rank only.
    touch = cells[:, :, :, None, None] == history[:, None, None, :, :2]
    result = history[:, :, 2:].float() / torch.tensor([3, 12])
    global_features = torch.cat([result.flatten(1), d.state[:, -1:].float() / 70], 1)
    unit = rank[:, :, 0]
    x = torch.cat(
        [
            d.tactics,
            LAND[cells].flatten(2),
            moved.float(),
            touch.flatten(2).float(),
            global_features[:, None, :].expand(-1, width, -1),
            torch.stack(
                [
                    unit / 10,
                    unit == 1,
                    unit == 10,
                    unit >= 7,
                    unit == 9,
                    logp(first),
                    logp(second),
                ],
                -1,
            ),
        ],
        -1,
    )
    return Batch(x, first, second)


class Policy(nn.Module):
    """Learn a correction relative to the two frozen policy distributions."""

    def __init__(self):
        super().__init__()
        self.action = nn.Sequential(
            nn.Linear(len(PRIOR) + 32, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(72, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, b):
        h = self.action(b.features)
        # Compare a move to the alternatives preferred by each frozen policy.
        contexts = [
            (x.softmax(1)[:, None, :] @ h).expand_as(h) for x in (b.fast, b.reply)
        ]
        delta = self.head(torch.cat([h, *contexts], -1)).squeeze(-1)
        return (
            (logp(b.fast) + logp(b.reply))
            .mul(0.5)
            .add(delta)
            .masked_fill(~torch.isfinite(b.reply), -torch.inf)
        )

    @torch.no_grad()
    def advance(self, actor, sims):
        live = [s for s in sims if not s.game.is_terminal()]
        if live:
            views = [s.decision() for s in live]
            choices = self(inputs(actor, views)).argmax(1).tolist()
            for s, v, j in zip(live, views, choices, strict=True):
                s.move(v.actions[j])
