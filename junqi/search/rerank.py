"""A small information-set Transformer for ranking legal moves before search."""

from math import exp

import numpy as np
import torch
from torch import nn

from junqi.models.policy import terrain

TERRAIN = terrain().numpy()


def inputs(v, cells, risks, actions):
    """Sixty square tokens. Enemy probabilities are from the public prefix."""
    board = np.zeros((60, 36), dtype=np.float32)
    for i, rank in enumerate(v.board):
        if rank < 0:
            board[i, 13:25] = cells[i]
        else:
            board[i, rank] = 1
    board[:, 25] = v.moved
    board[:, 26] = v.quiet / 70
    board[:, 27:32] = TERRAIN
    for k, event in enumerate(v.history[-2:][::-1]):
        board[event[1], 32 + 2 * k] = 1
        board[event[2], 33 + 2 * k] = 1
    return board, np.asarray(actions), np.array([risks.get(a, 0) for a in actions], np.float32)


class MoveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(36, 32)
        self.position = nn.Parameter(torch.randn(60, 32) * 0.1)
        self.layers = nn.Sequential(
            *[nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True) for _ in range(2)]
        )
        self.query = nn.Linear(32, 16)
        self.key = nn.Linear(32, 16)
        self.risk = nn.Parameter(torch.zeros(()))
        self.value = nn.Linear(32, 1)

    def forward(self, board, actions, risks):
        h = self.layers(self.project(board) + self.position)
        n = torch.arange(len(h), device=h.device)[:, None]
        src, dst = actions.unbind(-1)
        scores = (self.query(h[n, src]) * self.key(h[n, dst])).sum(-1) / 4
        return scores + self.risk * risks, self.value(h.mean(1)).squeeze(-1)


@torch.no_grad()
def rerank(model, v, cells, risks, prior):
    batch = [torch.from_numpy(x)[None] for x in inputs(v, cells, risks, v.actions)]
    scores = model(*batch)[0][0].tolist()
    # Apply only a bounded correction. Preserve every zero from safety filters.
    peak = max(q for p, q in zip(prior, scores, strict=True) if p)
    weights = [p * exp(7 * max(-0.5, q - peak)) if p else 0.0 for p, q in zip(prior, scores)]
    total = sum(weights)
    return [w / total for w in weights]
