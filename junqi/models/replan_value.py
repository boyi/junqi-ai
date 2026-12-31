"""Predicted action differences at the first and second public decision."""

import json
from pathlib import Path

import torch

from junqi.models.replan import WIDTH

MODEL = Path(__file__).resolve().parents[2] / "configs/replan127.json"


class Score(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Sequential(
            torch.nn.Linear(WIDTH, 12),
            torch.nn.SiLU(),
            torch.nn.Linear(12, 6),
            torch.nn.SiLU(),
            torch.nn.Linear(6, 1, bias=False),
        )

    def forward(self, x):
        a, b = self.value(x).squeeze(-1).unbind(-1)
        return (b - a).tanh()

    @torch.no_grad()
    def gain(self, pair):
        x = torch.tensor(pair, dtype=torch.float32)
        if x.shape != (2, WIDTH) or not x.isfinite().all():
            raise ValueError("invalid comparison")
        return self(x).item()

    def prefer(self, pair):
        return self.gain(pair) > 0.0


def restore(params):
    with torch.random.fork_rng(devices=[]):
        net = Score()
        net.load_state_dict(
            {k: torch.tensor(x, dtype=torch.float32) for k, x in params.items()}
        )
        if not all(p.isfinite().all() for p in net.parameters()):
            raise ValueError("invalid weights")
        return net.eval()


def load(path=MODEL):
    state = json.loads(path.read_text())
    return restore(state["root"]), restore(state["reply"])
