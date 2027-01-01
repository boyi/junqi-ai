"""Train on whole searched games. Give every game the same total weight."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from junqi._engine import Game
from torch.nn import functional as F

from junqi.challenge119 import reverse
from junqi.models import ledger
from scripts import aftermath_rows as archive
from scripts import column_games, margin_games, price_rows


def rows(g):
    board, first = g["board"], g["first"]
    a = Game(board, first)
    b = Game([-r for r in board[::-1]], first ^ 1)
    features = []
    for e in g["events"]:
        x = ledger.position(a, 0)
        if x != ledger.position(b, 1):
            raise ValueError("different armies after seat swap")
        features.append(x)
        if a.step(tuple(e[1:3])) != e or b.step(tuple(reverse(e)[1:3])) != list(
            reverse(e)
        ):
            raise ValueError("different battle")
    for game, side in ((a, 0), (b, 1)):
        if not game.is_terminal() or (game.get_rewards()[side] + 1) / 2 != g["score"]:
            raise ValueError("bad result")
    return features


def collect(folder, paths, workers):
    print("splits", margin_games.layouts(("160",), ("161",), ("162",)), flush=True)
    folder.mkdir()
    games = archive.source(paths)
    with ProcessPoolExecutor(workers) as pool:
        for name, groups in (("fit", price_rows.FIT), ("valid", price_rows.VALID)):
            items = []
            for job in column_games.archive.prev.schedule(groups):
                g = next(games)
                if job != (g["group"], g["game"], g["board"], g["first"]):
                    raise ValueError("wrong schedule")
                items.append(g)
            blocks = []
            for i, x in enumerate(pool.map(rows, items, chunksize=4), 1):
                blocks.append(torch.tensor(x, dtype=torch.float32))
                if not i % 256:
                    print(name, i, flush=True)
            lengths = [len(x) for x in blocks]
            batch = torch.cat(blocks)
            print(name, len(items), list(batch.shape), flush=True)
            with (folder / f"{name}.pt").open("xb") as f:
                torch.save(
                    {
                        "x": batch,
                        "lengths": lengths,
                        "scores": [g["score"] for g in items],
                    },
                    f,
                )
    if next(games, None) is not None:
        raise ValueError("extra games")


def dataset(folder, name):
    d = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
    x = d["x"]
    sizes = torch.tensor(d["lengths"])
    y = torch.tensor(d["scores"], dtype=x.dtype)
    if (
        sizes.sum() != len(x)
        or (sizes < 1).any()
        or not ((y == 1) | (y == 0) | (y == 0.5)).all()
    ):
        raise ValueError("invalid data")
    w = (len(x) / len(sizes)) / sizes
    return x, y.repeat_interleave(sizes), w.repeat_interleave(sizes)


def train(folder, seed, checkpoints=False):
    torch.manual_seed(seed)
    x, y, w = dataset(folder, "fit")
    net = ledger.Net()
    net.mean.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1)).clamp_min(0.15))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(12):
        for ids in torch.randperm(len(y)).split(512):
            out = net(x[ids])
            target = y[ids, None].expand_as(out)
            loss = F.binary_cross_entropy_with_logits(out, target, reduction="none")
            opt.zero_grad()
            (loss * w[ids, None]).mean().backward()
            opt.step()
        print(seed, epoch + 1, flush=True)
        if checkpoints and epoch + 1 in (1, 2, 4, 8):
            dest = folder / f"epoch-{epoch + 1}"
            dest.mkdir(exist_ok=True)
            with (dest / f"{seed}.pt").open("xb") as fp:
                torch.save(net.state_dict(), fp)
    with (folder / f"{seed}.pt").open("xb") as dst:
        torch.save(net.state_dict(), dst)


@torch.no_grad()
def evaluate(folder, checkpoints=False):
    x, y, w = dataset(folder, "valid")
    for epoch in (1, 2, 4, 8, 12) if checkpoints else (12,):
        print("epoch", epoch, flush=True)
        models = ledger.load(folder if epoch == 12 else folder / f"epoch-{epoch}")
        evaluate_models(models, x, y, w)


def evaluate_models(models, x, y, w):
    pred = torch.stack([net(x).sigmoid() for net in models]).mean(0)
    print(
        len(y),
        "mean",
        y.mean().item(),
        "brier",
        ((pred - y[:, None]).square() * w[:, None]).mean(0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("paths", type=Path, nargs="*")
    p.add_argument("--seed", type=int, choices=ledger.SEEDS)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--checkpoints", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.paths:
        if args.seed:
            p.error("prepare data separately")
        collect(args.folder, args.paths, args.workers)
    elif args.seed:
        train(args.folder, args.seed, args.checkpoints)
    else:
        evaluate(args.folder, args.checkpoints)
