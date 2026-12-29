"""Compare the pieces that can move and their competing destinations."""

from collections import Counter
from functools import lru_cache

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models import entry_replies
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, entrances
from junqi.search.safety import choices

WIDTH = entry_replies.WIDTH + 40


def rail(k):
    return k // 5 in (1, 5, 6, 10) or (5 <= k < 55 and k % 5 in (0, 4))


@lru_cache(maxsize=1024)
def spatial(v):
    guard = Guard(v, Evidence(v.history))
    safe = choices(v, guard=guard)
    enemy = moves(guard.possible, 1)
    own = Counter(j for _, j in v.actions)
    threat = Counter(j for _, j in enemy)
    home = v.board.index(12)
    defence = entrances(home)
    goal = set().union(*(entrances(j) for j in (1, 3) if 12 in guard.known.get(j, ())))
    last = [h[1:3] for h in v.history[-3:][::-1]]
    last.extend([(-1, -1)] * (3 - len(last)))
    rows = []
    for i, j in v.actions:
        row = []
        for k in (i, j):
            row.extend(
                [
                    k // 5 / 11,
                    k % 5 / 4,
                    k in CAMPS,
                    k in BASES,
                    rail(k),
                    k % 5 in (0, 4),
                    k in defence,
                    k in goal,
                    min(4, own[k]) / 4,
                    min(4, threat[k]) / 4,
                ]
            )
        m = (i, j)
        row.extend(
            [
                m in safe,
                m in guard.allowed,
                m in guard.hangs,
                m in guard.losses,
                m in guard.waste,
                m in guard.saves,
                m in guard.mates,
                m in guard.wins,
                bool(guard.danger),
                bool(guard.forced),
                (j // 5 - i // 5) / 11,
                (j % 5 - i % 5) / 4,
                i // 5 < 6 <= j // 5,
                j // 5 < 6 <= i // 5,
                v.quiet / 70,
                min(1, len(v.history) / 200),
                i == last[1][1],
                j == last[1][0] and i == last[1][1],
                i == last[0][0],
                last[0][1] in defence,
            ]
        )
        rows.append(row)
    return torch.tensor(rows, dtype=torch.float32)


@torch.no_grad()
def inputs(actor, views):
    x, legal = entry_replies.inputs(actor, views)
    n, pad = legal.shape
    cells = torch.zeros(n, pad, 2, dtype=torch.long)
    features = torch.zeros(n, pad, WIDTH - entry_replies.WIDTH)
    for i, v in enumerate(views):
        cells[i, : len(v.actions)] = torch.tensor(v.actions)
        features[i, : len(v.actions)] = spatial(v)
    return torch.cat((x, features), -1), legal, cells


def pool(z, group):
    """Never allow padding to compete with a real option from square zero."""
    index = group.unsqueeze(-1).expand_as(z)
    best = z.new_full((z.size(0), 60, z.size(-1)), -torch.inf)
    best.scatter_reduce_(1, index, z, reduce="amax")
    return best.gather(1, index).masked_fill(~torch.isfinite(z), 0)


class Tempo(nn.Module):
    features = staticmethod(inputs)

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 24), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(96, 40), nn.SiLU(), nn.Linear(40, 1))

    def forward(self, x, legal, cells):
        z = self.encoder(x)
        masked = z.masked_fill(~legal.unsqueeze(-1), -torch.inf)
        full = masked.amax(1, keepdim=True).expand_as(z)
        src, dst = cells.unbind(-1)
        features = torch.cat([z, full, pool(masked, src), pool(masked, dst)], -1)
        result = self.head(features).squeeze(-1)
        return result.masked_fill(~legal, -torch.inf)


def restore(weights):
    from junqi.models.formation import restore_into

    with torch.random.fork_rng(devices=[]):
        return restore_into(Tempo(), weights)
