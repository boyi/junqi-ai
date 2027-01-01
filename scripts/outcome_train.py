"""Fit the three-outcome control and the split-draw model on identical positions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.models import quiet_outcome as model
from junqi.search.endgame import mobile
from scripts import outcome_games as games


def target(score, quiet, remaining):
    if score == 0.5:
        if quiet + remaining < 70:
            raise ValueError("impossible draw")
        return 1 if quiet + remaining == 70 else 2
    if score not in (0, 1):
        raise ValueError("invalid outcome")
    return int(score) * 3


def examples(g):
    b, f, h, y = (g[k] for k in ("board", "first", "events", "score"))
    if games.ev.arena.result(b, f, h) != y:
        raise ValueError("mismatched label")
    result = []
    for seat in (0, 1):
        own = private_setup(b, seat)
        m = Memory(own, seat, f)
        other = Memory(own[::-1], 1 - seat, 1 - f)
        for t, e in enumerate(h[:-1], 1):
            m.push(e)
            other.push(reverse(e))
            if e[0] != seat:
                continue
            board = m.board[::-1] if seat else m.board
            # Memory holds friendly ranks as positive for both physical seats.
            if mobile(board, 0) > 7:
                continue
            if (
                board != (other.board if seat else other.board[::-1])
                or m.history != other.history
                or m.quiet != other.quiet
            ):
                raise ValueError("seat-dependent training input")
            # Derive the label only after closing the position's features.
            x = model.vector(board, tuple(m.history), m.quiet)
            result.append((x, target(1 - y if seat else y, m.quiet, len(h) - t)))
    return result


def inputs(source):
    plan = games.report.prev.schedule(games.GROUPS["train"])
    with source.open() as f:
        for key in plan:
            g = json.loads(next(f, "null"))
            if not g or key != tuple(g[k] for k in ("group", "game", "board", "first")):
                raise ValueError("wrong training schedule")
            yield g


def dataset(source, workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(examples, inputs(source), chunksize=4))
    x, y = zip(*(pair for row in rows for pair in row), strict=True)
    print(
        "games, nonempty, positions, counts",
        len(rows),
        sum(map(bool, rows)),
        len(x),
        np.bincount(y),
        flush=True,
    )
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y)


def fit(x, y, classes, seed):
    torch.manual_seed(seed)
    if classes == 3:
        y = torch.tensor([0, 1, 1, 2])[y]
    net = model.Net(classes)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.25))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    for epoch in range(16):
        if epoch == 12:
            opt.param_groups[0]["lr"] = 0.001
        for idx in torch.randperm(len(x)).split(512):
            loss = cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def run(source, output, workers):
    torch.set_num_threads(1)
    output.mkdir()
    x, y = dataset(source, workers)
    for classes in (4, 3):
        nets = [fit(x, y, classes, s) for s in model.SEEDS]
        p = output / f"{classes}.pt"
        torch.save([m.state_dict() for m in nets], p)
        check = model.restore(p)
        if not torch.equal(model.predict(nets, x[:20]), model.predict(check, x[:20])):
            raise ValueError("save/load mismatch")
        print("saved", classes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
