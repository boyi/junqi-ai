"""Estimate a surviving senior's exposure to an immediate bomb reply."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.models.contact import WIDTH, encode, quotas
from junqi.search.evidence import ORIGINS


def eligible(v, move):
    i, j = move
    return 7 <= v.board[i] <= 9 and j not in BASES


def roles(v, ev, move):
    """Use occupancy after a successful attack, before knowing the actual outcome."""
    i, j = move
    after = [-10 if x < 0 else x for x in v.board]
    after[i], after[j] = 0, v.board[i]
    sources = {ev.at[a] for a, b in moves(after, 1) if b == j}
    target = ev.at.get(j)
    return [[int(t == target), int(t in sources)] for t in ORIGINS]


@torch.no_grad()
def tokens(v, ev, pred, contact):
    x = torch.tensor(encode(v, ev, pred), dtype=torch.float32)
    refined = contact(x)
    return torch.cat((x, quotas(refined, 16)), dim=1), refined


def baseline(p, role, rank):
    """Independence prior for mover survival and a bomb along a legal route."""
    target, reply = role.unbind(-1)
    # The attacker beats every strictly lower officer, or lands on an empty cell.
    ranks = torch.arange(1, 13, device=p.device)
    victim = (p * target[..., None]).sum(1)
    wins = (victim * (ranks < rank[:, None])).sum(1)
    losses = (victim * (ranks >= rank[:, None])).sum(1)
    alive = torch.where(losses == 0, 1.0, wins / (wins + losses).clamp_min(1e-12))
    risk = 1 - (1 - p[..., 9] * reply).prod(1)
    return torch.stack([alive, risk], 1).clamp(0, 1)


def forecast(prior, shift):
    """Finite odds corrections preserve zero and unit probability constraints."""
    odds = shift.clamp(-6, 6).exp() * prior
    return odds / ((1 - prior) + odds)


class Cover(nn.Module):
    def __init__(self):
        super().__init__()
        self.piece = nn.Sequential(nn.Linear(WIDTH + 12, 32), nn.SiLU())
        self.adjust = nn.Sequential(nn.Linear(101, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, x, role, rank):
        h = self.piece(x)
        focus = torch.bmm(role.transpose(1, 2), h).flatten(1)
        mover = (rank[:, None] == rank.new_tensor([7, 8, 9])).to(x.dtype)
        prior = baseline(x[..., -12:], role, rank)
        z = torch.cat((h.mean(1), focus, mover, prior), 1)
        return forecast(prior, self.adjust(z))


def restore(state):
    net = Cover()
    ref = net.state_dict()
    if not isinstance(state, dict) or state.keys() != ref.keys():
        raise ValueError("invalid cover state")
    for k, x in state.items():
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != ref[k].shape
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
            or x.abs().max() > 100
        ):
            raise ValueError("invalid cover parameters")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)
