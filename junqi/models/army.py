"""Estimate complete rear formations from one player's observations."""

from math import log1p

import torch
from torch import nn

from junqi.envs.game import Memory, View
from junqi.models.formation import BASIS, RIGHT, WIDTH
from junqi.models.formation import features as rear_features
from junqi.search.evidence import ORIGINS, RANKS

CHANNELS = WIDTH + 4
REFLECT = [ORIGINS.index(i + 4 - 2 * (i % 5)) for i in ORIGINS]


def transcript(own, side, first, events):
    """An observation after the last public event, including a terminal one.

    As in Memory, own must contain our setup only. This is not a decision:
    there are no actions and no access to the referee or the opponent's side.
    """
    memory = Memory(own, side, first)
    for event in events:
        memory.push(event)
    step = -1 if side else 1
    return View(
        tuple(memory.board[::step]),
        tuple(memory.moved[::step]),
        memory.quiet,
        (),
        tuple(memory.history),
    )


def features(v, ev):
    rear = rear_features(v, ev)
    rows = []
    for i in ORIGINS:
        cell = ev.location.get(i)
        if i < 10:
            row = rear[i]
        else:
            row = [float(r in ev.options[i]) for r in RANKS]
            row.extend([float(cell is None), float(bool(ev.steps[i]))])
            row.extend([0.0] * (WIDTH - len(row)))
        row.extend(
            [
                log1p(ev.steps[i]),
                log1p(ev.kills[i]),
                (cell // 5 - i // 5) / 11 if cell is not None else 0.0,
                abs(cell % 5 - i % 5) / 4 if cell is not None else 0.0,
            ]
        )
        rows.append(row)
    return rows


class Army(nn.Module):
    """Shared token encoder and a symmetric two-sided readout over 168 layouts."""

    def __init__(self):
        super().__init__()
        self.token = nn.Sequential(nn.Linear(CHANNELS, 16), nn.SiLU())
        self.context = nn.Sequential(
            nn.Linear(16 * len(ORIGINS), 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 14),
        )

    def forward(self, rows, allowed):
        h = self.token(rows)
        sides = torch.stack((h, h[:, REFLECT]), 1)
        z = self.context(sides.flatten(2))
        scores = (z @ BASIS.T).gather(1, RIGHT.view(1, 1, -1).expand(len(h), 1, -1))
        return scores.squeeze(1).masked_fill(~allowed, -torch.inf)
