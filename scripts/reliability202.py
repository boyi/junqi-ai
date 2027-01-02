"""Aggregate probability reliability without exporting any positions or moves."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from junqi import challenge191
from junqi.models.battle202 import CLASSES, load
from scripts.labels202 import extract
from scripts.metrics202 import controls, records


@torch.no_grad()
def reliability(items, model):
    x = torch.tensor([r[0] for r in items], dtype=torch.float32)
    y = torch.tensor([r[1] for r in items])
    p = x[:, :4]
    q = model(x).softmax(1)
    for name, values in (("baseline", p), ("learned", q)):
        peak, decision = values.max(1)
        correct = decision == y
        actual = values[torch.arange(len(y)), y]
        for bound in (0.0, 0.9):
            mask = peak >= bound
            if mask.any():
                print(
                    name,
                    bound,
                    int(mask.sum()),
                    float(peak[mask].mean()),
                    int(correct[mask].sum()),
                )
        print(name, "below5%", int((actual < 0.05).sum()))
    change = p[torch.arange(len(y)), y].log() - q[torch.arange(len(y)), y].log()
    if not torch.isfinite(change).all():
        raise ValueError("unscorable label")
    by_game = Counter()
    for value, (_, _, game, _) in zip(change.tolist(), items, strict=True):
        by_game[game] += value
    print("block comparison", Counter(int(np.sign(z)) for z in by_game.values()))
    for t, label in enumerate(CLASSES):
        mask = y == t
        print(
            label,
            int(mask.sum()),
            float(p[:, t].sum()),
            float(q[:, t].sum()),
            float(change[mask].sum()),
        )
    moving = torch.tensor([r[3] for r in items])
    for mask in (moving, ~moving):
        print(
            "moved" if mask is moving else "stationary",
            int(mask.sum()),
            float(change[mask].sum()),
        )


def audit(data, net, search, volunteers=False):
    rows = defaultdict(list)
    for i, b, f, r in data:
        h = r["events"]
        for k, m, x, y, played in extract(b, f, h, search):
            if volunteers and h[k][0] != 0:
                continue
            # First 38 slots are outcome, rank posterior, attacker and support.
            # Slot 40 measures number of moves of the target.
            item = (x, y, i, x[40] > 0)
            rows["all"].append(item)
            rows["played" if played else "unplayed"].append(item)
    for name, items in sorted(rows.items()):
        print(name)
        reliability(items, net)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/battle202.json"))
    p.add_argument("--volunteers", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    net = load(json.loads(a.weights.read_text()))
    search = challenge191.load()[1].player.actor.search
    data = records(a.path) if a.volunteers else controls(a.path)
    audit(data, net, search, a.volunteers)
