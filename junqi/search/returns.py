"""Estimate move returns by averaging over possible public combat results."""

from math import exp

import numpy as np
import torch
from torch import nn

from junqi.search.evidence import combat
from junqi.search.rerank import inputs


def combat_mass(v, cells, guard, actions):
    """Conditional probabilities using only the moving player's evidence."""
    mass = np.zeros((len(actions), 5), dtype=np.float32)
    for k, (i, j) in enumerate(actions):
        if not v.board[j]:
            mass[k, 0] = 1
            continue
        options = guard.known[j]
        total = sum(cells[j][r - 1] for r in options)
        for r in options:
            p = cells[j][r - 1] / total if total else 1 / len(options)
            mass[k, combat(v.board[i], r)] += p
    return mass


def outcomes(v, cells, guard, risks, actions):
    return (*inputs(v, cells, risks, actions), combat_mass(v, cells, guard, actions))


class ReturnNet(nn.Module):
    """One shared board, one return for each possible result of each move."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(36, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(),
        )
        self.baseline = nn.Sequential(nn.Linear(16 * 60, 32), nn.ReLU(), nn.Dropout(0.25))
        self.head = nn.Sequential(
            nn.Linear(2 * (36 + 16) + 32 + 6, 48), nn.ReLU(),
            nn.Linear(48, 4),
        )

    def forward(self, board, actions, risk, mass):
        n, width = actions.shape[:2]
        h = self.stem(board.transpose(1, 2).reshape(n, 36, 12, 5))
        local = torch.cat([board, h.flatten(2).transpose(1, 2)], -1)
        ends = local[torch.arange(n, device=actions.device)[:, None, None], actions].flatten(2)
        context = self.baseline(h.flatten(1))[:, None, :].expand(-1, width, -1)
        x = torch.cat([ends, context, risk.unsqueeze(-1), mass], -1)
        values = self.head(x).sigmoid()
        # Taking the opponent's flag ends the game immediately.
        values = torch.cat([values, torch.ones_like(values[..., :1])], -1)
        return (values * mass).sum(-1), values


@torch.no_grad()
def adjust(ranked, net, exchange_odds, v, cells, guard, risks):
    """Rescore surviving moves only, before spending the deep search budget."""
    if guard.forced or guard.danger:
        return
    actions = sorted(ranked)
    mass = combat_mass(v, cells, guard, actions)
    if net is not None:
        x = (*inputs(v, cells, risks, actions), mass)
        q, _ = net(*(torch.from_numpy(t)[None] for t in x))
        scores = q[0].tolist()
        peak = max(scores)
        for a, score in zip(actions, scores, strict=True):
            ranked[a] *= exp(7 * (score - peak))
    if exchange_odds:
        # Outcome 2 loses the attacker without removing the target. Keep
        # probes and sacrifices possible even when the model is confident.
        for a, loss in zip(actions, mass[:, 2].tolist(), strict=True):
            ranked[a] *= max(0.02, min(1.0, 2 * (1 - loss)))
