"""A masked reply policy distilled from search, used only inside paired rollouts."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.models.informed import PRIOR
from junqi.models.policy import Actor


def geometry():
    """Local road and distant straight rail context, not legal move masks."""
    road, rail = torch.zeros(2, 60, 60)
    for i in range(60):
        board = [0] * 60
        board[i] = 2
        for _, j in moves(board, 0):
            local = max(abs(i // 5 - j // 5), abs(i % 5 - j % 5)) == 1
            graph = road if local else rail
            graph[i, j] = graph[j, i] = 1
    for graph in (road, rail):
        graph /= graph.sum(-1, keepdim=True).clamp_min(1)
    return road, rail


class Replies(nn.Module):
    """Correct the frozen fast policy using the context at both endpoints."""

    def __init__(self, policy):
        super().__init__()
        self.fast = Actor(informed=True)
        self.fast.load_state_dict(policy)
        self.fast.requires_grad_(False)
        road, rail = geometry()
        self.register_buffer("road", road, persistent=False)
        self.register_buffer("rail", rail, persistent=False)
        self.project = nn.Linear(12, 16)
        self.mix = nn.ModuleList([nn.Linear(48, 16) for _ in range(2)])
        self.score = nn.Sequential(
            nn.Linear(32 + len(PRIOR), 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, data):
        prior = self.fast(data)
        state = data.state
        terrain = self.fast.encoder.terrain.expand(len(state), -1, -1)
        pieces = self.fast.encoder.rank(state[:, :60])
        x = torch.cat([pieces, state[:, 60:120, None].float(), terrain], -1)
        h = torch.tanh(self.project(x))
        for layer in self.mix:
            h = h + torch.tanh(layer(torch.cat([h, self.road @ h, self.rail @ h], -1)))
        rows = torch.arange(len(h), device=h.device)[:, None, None]
        ends = h[rows, data.actions].flatten(2)
        correction = self.score(torch.cat([ends, data.tactics], -1)).squeeze(-1)
        return (prior + correction).masked_fill(~data.mask, -torch.inf)

    def learned(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("fast.")}


def restore(policy, learned):
    with torch.random.fork_rng(devices=[]):
        actor = Replies(policy)
    if set(actor.learned()) != set(learned) or not all(
        torch.isfinite(v).all() for v in learned.values()
    ):
        raise ValueError("invalid reply weights")
    actor.load_state_dict({**actor.state_dict(), **learned})
    return actor.eval()
