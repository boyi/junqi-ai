"""Contextual rank predictions from piece tracks and visible events only."""

import torch
from torch import nn

from junqi.search.evidence import ORIGINS


def trace(history):
    """Associate each public action with the enemy identity it involved.

    Tags 1..25 follow original squares through moves and captures. Our own
    quiet moves carry tag 26. A zero tag is reserved for padding.
    """
    at = {i: k for k, i in enumerate(ORIGINS, 1)}
    events = []
    for ply, (away, i, j, outcome, own, _, _) in enumerate(history):
        if away:
            tag = at.pop(i)
            if outcome in (0, 1, 4):
                at[j] = tag
        elif outcome:
            tag = at[j]
            if outcome != 2:
                del at[j]
        else:
            tag = 26
        events.append(
            (tag, i, j, 5 * away + outcome, own, min(ply, 63), min(len(history) - ply, 32))
        )
    return events


class Tracks(nn.Module):
    """Pool all past events by identity, then attend across the whole army."""

    def __init__(self):
        super().__init__()
        self.cell = nn.Embedding(61, 8)
        self.kind = nn.Embedding(10, 4)
        self.own = nn.Embedding(13, 4)
        self.step = nn.Embedding(64, 4)
        self.age = nn.Embedding(33, 4)
        self.event = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 12))
        self.project = nn.Linear(66, 32)
        self.context = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.08, batch_first=True)
        self.head = nn.Linear(32, 12)

    def forward(self, tokens, base, events):
        n = len(tokens)
        if events is None:
            track = base.new_zeros(n, 25, 12)
            global_moves = track
        else:
            tag, i, j, kind, own, step, age = events.unbind(-1)
            parts = [
                self.cell(i),
                self.cell(j),
                self.kind(kind),
                self.own(own),
                self.step(step),
                self.age(age),
            ]
            h = self.event(torch.cat(parts, -1))
            ids = torch.arange(1, 27, device=tag.device)[None, :, None]
            mask = (ids == tag[:, None, :]).float()
            pooled = mask.bmm(h) / mask.sum(-1, keepdim=True).clamp_min(1).sqrt()
            track = pooled[:, :25]
            global_moves = pooled[:, 25:].expand_as(track)
        x = torch.cat(
            (
                self.cell(tokens[..., 0]),
                self.cell(tokens[..., 1]),
                tokens[..., 2:].float(),
                base.softmax(-1),
                track,
                global_moves,
            ),
            -1,
        )
        residual = self.head(self.context(self.project(x)))
        return base + residual


@torch.no_grad()
def infer(model, tokens, base, history):
    events = None
    if history is not None:
        events = torch.tensor(trace(history), dtype=torch.long).reshape(1, -1, 7)
    return model(tokens, base, events)
