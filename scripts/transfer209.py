"""Test synthetic gains on archived 140 armies, used only to adjudicate both lines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from junqi.agents.inference import neural_prior
from junqi.models import delta209 as model
from junqi.search.reflection import flip, reflected
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import roll209, table209
from scripts.fresh198 import games, player
from scripts.samples203 import references


def cases(root, path):
    by_game = defaultdict(list)
    for r in table209.read(path):
        if r["group"] >= 16:
            by_game[r["game"]].append(r)
    for n, (group, b, f, h) in enumerate(references(root)):
        if group < 16:
            continue
        for row in by_game.pop(n, []):
            pair = roll209.unpack(row)
            a, t, line = games.orient(b, f, h, row["seat"])
            if a.index(12) % 5 < 2:
                a, line = flip(a), reflected(line)
            k = len(row["events"])
            old = tuple(line[k][1:3])
            if (
                group != row["group"]
                or list(a[30:]) != row["own"]
                or line[:k] != row["events"]
                or t != line[0][0]
                or old not in (pair.hit, pair.quiet)
            ):
                raise ValueError("mismatched held prefix")
            yield n // 4, pair, old, a, table209.targets(row["paths"])
    if by_game:
        raise ValueError("unused held records")


@torch.no_grad()
def evaluate(records, folder):
    actor = player().actor
    nets = [model.load(folder / (name + ".pt")) for name in ("direct", "joint")]
    data = []
    for group, pair, old, b, targets in records:
        x = torch.tensor([model.encode(actor, pair)], dtype=torch.float32)
        prior = dict(
            zip(pair.view.actions, neural_prior(actor, pair.view), strict=True)
        )
        choose = [old == pair.hit, prior[pair.hit] >= prior[pair.quiet]]
        choose.extend(model.predict(net, x).item() >= 0 for net in nets)
        # Decisions are fixed before the referee instantiates the real board.
        sims = []
        for m in (pair.hit, pair.quiet):
            s = Simulation(b, pair.view.history)
            if s.decision() != pair.view:
                raise ValueError("real board changed decision")
            s.move(m)
            sims.append(s)
        data.append((group, choose, targets[1:3], sims))
    for k in range(0, len(data), 32):
        finish(actor, [s for *_, sims in data[k : k + 32] for s in sims])
    for group, choices, sampled, sims in data:
        real = [roll209.result(s)[0] for s in sims]
        yield group, choices, sampled, real


def compare(rows):
    group, choices, sampled, real = map(np.asarray, zip(*rows, strict=True))
    unique, index = np.unique(group, return_inverse=True)
    ix = np.random.default_rng(209).integers(len(unique), size=(10000, len(unique)))
    denom = np.bincount(index)[ix].sum(axis=1)
    for name, values in (("simulated", sampled), ("archive", real)):
        out = {
            "positions": len(values),
            "blocks": len(unique),
            "hit": float(values[:, 0].mean()),
            "quiet": float(values[:, 1].mean()),
        }
        selected = np.where(choices, values[:, 0, None], values[:, 1, None])
        for col, label in enumerate(("played", "prior", "direct", "joint")):
            delta = selected[:, col] - selected[:, 0]
            diffs = np.bincount(index, weights=delta)[ix].sum(axis=1) / denom
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            out[label] = [
                int((choices[:, col] != choices[:, 0]).sum()),
                float(selected[:, col].mean()),
                float(delta.mean()),
                float(lo),
                float(hi),
            ]
        print(name, json.dumps(out, sort_keys=True), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("rows", type=Path)
    p.add_argument("models", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    compare(list(evaluate(cases(args.archive, args.rows), args.models)))
