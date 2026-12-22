"""Train a spatial value model on the same frozen games used for 005."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as loss

from junqi.search.train import samples
from junqi.training.storage import save


class SpatialValue(nn.Module):
    """Predict the result from each army's perspective with shared weights."""

    def __init__(self):
        super().__init__()
        self.rank = nn.Embedding(25, 8)
        self.stem = nn.Sequential(
            nn.Conv2d(9, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 8, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(480, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # Rotate and exchange armies. Reversing perspective negates the score.
        boards, turn = x[:, :60], x[:, 60:]
        cells = torch.cat([boards, -boards.flip(1)]) + 12
        side = torch.cat([turn, -turn]).unsqueeze(-1).expand(-1, 60, 1)
        features = torch.cat([self.rank(cells), side.float()], -1)
        a, b = self.stem(features.transpose(1, 2).reshape(-1, 9, 12, 5)).chunk(2)
        return (a - b).squeeze(-1)


def train(base, games, out, epochs=6, seed=606):
    if out.exists() or epochs < 1:
        raise ValueError("choose a new output folder and positive epoch count")
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    checkpoint = torch.load(base, map_location="cpu", weights_only=True)
    if checkpoint["kind"] != "search":
        raise ValueError("expected a TACTIC-005 checkpoint")
    boards, results, _, _, valid = samples(games, 505)
    ids = (~valid).nonzero().flatten()
    model = SpatialValue()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    out.mkdir(parents=True)
    best, report = float("inf"), []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in ids[torch.randperm(len(ids))].split(256):
            x = boards[batch]
            if torch.rand(()) < 0.5:
                x[:, :60] = x[:, :60].reshape(-1, 12, 5).flip(2).flatten(1)
            opt.zero_grad(set_to_none=True)
            loss(model(x), results[batch]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(x) for x in boards[valid].split(512)])
            validation = loss(pred, results[valid]).item()
        report.append(dict(epoch=epoch, value_loss=validation))
        print(report[-1], flush=True)
        if validation < best:
            best = validation
            save(
                out / "actor.pt",
                dict(checkpoint, kind="guarded", value=model.state_dict(), value_epoch=epoch),
            )
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "games", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    train(**vars(parser.parse_args()))
