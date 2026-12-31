"""Estimate a joint minefield from legal identities and past choices."""

import torch
from torch import nn

from junqi.models.army import REFLECT
from junqi.models.formation import BASIS, RIGHT, restore_into
from junqi.models.inaction import evidence, restore
from junqi.models.shield import WIDTH, encode
from junqi.search.joint import LAYOUTS, MINES


class Belief(nn.Module):
    """Both flag orientations share a context encoder and evidence weight."""

    def __init__(self):
        super().__init__()
        self.register_buffer("prior", torch.zeros(len(LAYOUTS)))
        self.token = nn.Sequential(
            nn.Linear(WIDTH + 6, 32), nn.SiLU(), nn.Linear(32, 12)
        )
        self.context = nn.Sequential(
            nn.Linear(300, 80), nn.SiLU(), nn.Dropout(0.12), nn.Linear(80, 15)
        )
        self.local = nn.Sequential(nn.Linear(12, 16), nn.SiLU(), nn.Linear(16, 1))
        self.hazard = nn.Parameter(torch.full((6,), -1.5))

    def forward(self, x, allowed, ratio):
        h = self.token(x)
        sides = torch.stack((h, h[:, REFLECT]), 1)
        z = self.context(sides.flatten(2))
        scores = (
            (z[:, :, :14] @ BASIS.T)
            .gather(1, RIGHT.view(1, 1, -1).expand(len(x), 1, -1))
            .squeeze(1)
        )
        exposure = x[:, :10, WIDTH - 6 : WIDTH] @ nn.functional.softplus(self.hazard)
        local = self.local(h[:, :10]).squeeze(-1)
        # A single coefficient for all layouts of the same public history.
        # The log likelihood is only defined up to a constant per history.
        weight = (z[:, :, 14].mean(1, keepdim=True) - 1).sigmoid()
        result = self.prior + scores + (local + exposure) @ MINES.T + weight * ratio
        return result.masked_fill(~allowed, -torch.inf)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        return (
            restore(state["choice"]),
            restore_into(Belief(), state["belief"]),
            state["ablate"],
        )


@torch.no_grad()
def distribution(nets, history):
    model, net, ablate = nets
    x, allowed = encode(history)
    if ablate:
        summary = x.new_zeros((25, 6))
        ratio = x.new_zeros(len(LAYOUTS))
    else:
        ll, summary = evidence(model, history)
        ratio = (ll - ll[allowed].max()).masked_fill(~allowed, 0).float()
    features = torch.cat((x, summary), 1)
    return net(features[None], allowed[None], ratio[None])[0].double().softmax(0)
