"""Next-action accuracy under observed histories. No deployments or moves are emitted."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge140
from junqi.models import tempo_reply as net
from scripts import reexposure_games as games
from scripts import tempo_fit


def events(g, side=None):
    for v, label in tempo_fit.positions(g):
        if side is None or side == (g["first"] ^ (len(v.history) % 2)):
            yield v, label


def attack(v, idx):
    i, j = v.actions[idx]
    return v.board[i] == 10 and v.board[j] < 0


@torch.no_grad()
def evaluate(actor, policy, rows):
    total = Counter()
    batch = []

    def count(items):
        vs, ys = zip(*items, strict=True)
        data = net.inputs(actor, vs)
        ply = torch.tensor([len(v.history) + 1 for v in vs])
        y = torch.tensor(ys)
        keep = tempo_fit.allowed(data, y)
        total["n"] += len(vs)
        total["blocked"] += int((~keep).sum())
        real = torch.tensor([attack(v, k) for v, k in items])
        total["bomb"] += int(real.sum())
        # Force the first ply. The old rollout uses replies for plies 2 and 3.
        old = torch.where((ply <= 3)[:, None], data.reply, data.fast)
        for name, z in (("old", old), ("always", data.reply), ("new", policy(data))):
            hits = z.argmax(1)
            total[name] += int((hits == y).sum())
            total[name + "_nll"] += float(
                -z[keep].log_softmax(1).gather(1, y[keep, None]).sum()
            )
            fire = torch.tensor(
                [attack(v, i) for v, i in zip(vs, hits.tolist(), strict=True)]
            )
            total[name + "_bomb"] += int(fire.sum())
            total[name + "_overlap"] += int((fire & real).sum())
            total[name + "_exact"] += int(((hits == y) & real).sum())
            for stop in (3, 8, 16):
                total[name + str(stop)] += int(((hits == y) & (ply <= stop)).sum())
        for stop in (3, 8, 16):
            total["n" + str(stop)] += int((ply <= stop).sum())

    for row in rows:
        batch.append(row)
        if len(batch) == 256:
            count(batch)
            batch.clear()
    if batch:
        count(batch)
    for name in ("old", "always", "new"):
        k = name + "_nll"
        n = total["n"] - total["blocked"]
        total[k] = round(total[k] / n, 6) if n else None
    return dict(total)


def records(path):
    for g in games.stream(path):
        if g["group"] not in ("172", "173", "175"):
            raise ValueError("training group")
        yield from events(g)


def live(path, side):
    from scripts.reexposure_audit import human

    for b, f, h in human(path):
        yield from events({"board": b, "first": f, "events": h}, side)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--volunteers114", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    actor = challenge140.load()[1].player.actor
    model = tempo_fit.load(a.model)
    if a.volunteers114:
        for seat, key in enumerate(("computer", "human")):
            print(
                key,
                json.dumps(evaluate(actor, model, live(a.path, seat)), sort_keys=True),
            )
    else:
        print(json.dumps(evaluate(actor, model, records(a.path)), sort_keys=True))
