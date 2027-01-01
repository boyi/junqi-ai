"""A symmetric score for two armies at a *sampled* leaf, never for choosing moves there."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.guard import entrances

SEEDS = (16211, 16212, 16213)
STOCK = 11
WIDTH = STOCK + 10 + 28


def army(b, quiet, active):
    """Own ranks, masked enemy occupancy and a flag only if revealed to this side."""
    if b.count(12) != 1 or any(r < 0 and r not in (-12, -13) for r in b):
        raise ValueError("expected a live masked board")
    inventory = [b.count(r) for r in range(1, 12)]
    actions = moves(b, 0)
    sources = {i for i, _ in actions}
    mobile = [sum(b[i] == r for i in sources) for r in range(1, 11)]
    targets = {j for _, j in actions if b[j] < 0}
    contacts = {i for i, j in actions if b[j] < 0}
    flag = b.index(12)
    shield = entrances(flag)
    reach = {j for _, j in actions}
    attacking = {i for i in sources if i < 30}
    forward = {i for i in attacking if i < 10}
    bases = {j for j in (1, 3) if b[j] < 0}
    if -12 in b:
        bases = {b.index(-12)}
    nearby = set().union(*(entrances(j) for j in bases))
    return (
        *inventory,
        *mobile,
        active,
        quiet / 70,
        len(sources),
        len(actions),
        len(reach),
        len(targets),
        len(contacts),
        max((b[i] for i in sources if b[i] <= 9), default=0),
        sum(5 <= b[i] <= 9 for i in contacts),
        sum(b[i] == 1 for i in contacts),
        sum(b[i] == 10 for i in contacts),
        sum(i in CAMPS for i in sources),
        sum(1 <= b[i] <= 10 for i in BASES),
        len(attacking),
        len(forward),
        sum(5 <= b[i] <= 9 for i in attacking),
        sum(b[i] == 1 for i in attacking),
        sum(b[i] == 10 for i in attacking),
        len({i for i, j in actions if j < 10}),
        int(-12 in b),
        len(reach & bases),
        len(reach & nearby),
        len(nearby & sources),
        sum(b[j] == 11 for j in shield),
        sum(1 <= b[j] <= 10 for j in shield),
        sum(b[j] < 0 for j in shield),
        sum(j in reach for j in shield),
        sum(b[j] < 0 for j in range(50, 60)),
    )


def position(game, side):
    """Only for offline supervision or a sampled hypothesis after a rollout."""
    if game.is_terminal():
        raise ValueError("use exact terminal rewards")
    result = []
    for p in (side, 1 - side):
        b, _, quiet = game.get_observation(p)
        result.append(army(b[::-1] if p else b, quiet, game.current_player() == p))
    return tuple(result)


class Pair(nn.Module):
    """Estimate a score with complementary predictions for the opposite seats."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Linear(2 * width, 48),
            nn.SiLU(),
            nn.Linear(48, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        sides = x[:, :, : self.width]
        utility = self.net(torch.cat((sides, sides.flip(1)), 2)).squeeze(2)
        return utility[:, 0] - utility[:, 1]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.stock = Pair(STOCK)
        self.full = Pair(WIDTH)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (2, WIDTH):
            raise ValueError("bad shape")
        z = ((x - self.mean) / self.scale).clamp(-5, 5)
        return torch.stack([self.stock(z), self.full(z)], 1)


def load(folder):
    models = []
    for seed in SEEDS:
        net = Net()
        net.load_state_dict(
            torch.load(folder / f"{seed}.pt", map_location="cpu", weights_only=True)
        )
        if (net.scale <= 0).any() or not all(
            torch.isfinite(t).all() for t in net.state_dict().values()
        ):
            raise ValueError("invalid weights")
        models.append(net.eval())
    return models


@torch.no_grad()
def estimate(models, rows):
    if not models or any(net.training for net in models):
        raise ValueError("expected frozen networks")
    x = torch.tensor(rows, dtype=torch.float32)
    y = torch.stack([net(x).sigmoid() for net in models]).mean(0)
    if not torch.isfinite(y).all():
        raise ValueError("invalid score")
    return y
