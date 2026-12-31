"""Monte Carlo critic for paired hypothetical seats after an attack and reply."""

from math import fsum

import torch
from torch import nn

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.models.position_value import WIDTH
from junqi.search.outlook import DRAWS, SEED, branch, draws
from junqi.search.paired_reply import check
from junqi.search.response import ResponsePlayer, decide, select

SEEDS = (1087, 1091, 1093)


class Duplex(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.body = nn.Sequential(nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 24))
        self.head = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x):
        first, second = self.body(((x - self.mean) / self.scale).clamp(-6, 6)).unbind(1)
        return self.head(torch.cat([first, second, first * second], 1))


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("seeds") != SEEDS or len(payload["states"]) != len(SEEDS):
        raise ValueError("expected 108 paired ensemble")
    nets = []
    with torch.random.fork_rng(devices=[]):
        for state in payload["states"]:
            net = Duplex()
            net.load_state_dict(state)
            if (
                not all(torch.isfinite(t).all() for t in state.values())
                or (net.scale < 0.1).any()
            ):
                raise ValueError("invalid paired weights")
            nets.append(net.eval().requires_grad_(False))
    return nets


@torch.no_grad()
def predict(nets, x):
    if (
        not nets
        or x.ndim != 3
        or x.shape[1:] != (2, WIDTH)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("invalid view pairs")
    y = torch.stack([net(x) for net in nets])
    return y[:, :, 0].sigmoid().mean(0), y[:, :, 1:].clamp(max=2).exp().mean(0)


def estimate(models, rows, masses):
    # Terminal values are already exact, and always in root coordinates.
    live = [row for row in rows if isinstance(row[1], list)]
    ys = (
        predict(models, torch.tensor(live, dtype=torch.float32))[0].tolist()
        if live
        else []
    )
    it = iter(ys)
    scores = [next(it) if isinstance(y, list) else y for _, y in rows]
    diff = fsum(
        w * (b - a) for w, a, b in zip(masses, scores[::2], scores[1::2], strict=True)
    )
    return diff, scores


class DuplexPlayer(ResponsePlayer):
    def __init__(self, base, ranking, weights, critic):
        super().__init__(base, ranking, weights)
        self.critic = load(critic)

    def forecast(self, v, old, q):
        check(v)
        if select(v, old, q) == old:
            return

        def reply(u):
            p = probabilities(self.actor, u)
            return u.actions[p.index(max(p))]

        rows, masses = [], []
        for _, w, b in draws(self.actor, self.nets, v, old, DRAWS, SEED):
            masses.append(w)
            for m in (old, q.move):
                rows.append(branch(b, v, m, reply)[0])
        return estimate(self.critic, rows, masses)[0]

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        old, q = decide(self.actor, self.rankers, self.nets, v, used)
        delta = self.forecast(v, old, q)
        return rotate(
            q.move if delta is not None and delta > 0 else old, side
        ), used or q is not None
