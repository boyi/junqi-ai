"""Train on paired score differences. Select epochs on development boards only."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from junqi.envs.game import bucket
from junqi.formation_pool import SPLITS
from junqi.models.assault import WIDTH, Advantage, restore
from scripts.crossed_pairs import identity


def read(paths, split, seen):
    xs, scores, hits, groups = [], [], [], []
    count = 0
    for path in paths:
        with path.open() as f:
            for row in map(json.loads, f):
                b = row["board"]
                for half in (b[30:], [-r for r in b[:30][::-1]]):
                    key = identity(half)
                    if key in seen or bucket(half) not in SPLITS[split]:
                        raise ValueError("split or reflection overlap")
                    seen.add(key)
                used = set()
                for case in row["cases"]:
                    key = case["first"], case["side"]
                    if (
                        key in used
                        or any(k not in (0, 1) for k in key)
                        or (case["t"] + key[0]) % 2 != key[1]
                        or case["result"] not in (1, 2, 3)
                        or len(case["x"]) != WIDTH
                    ):
                        raise ValueError("bad pair")
                    used.add(key)
                    xs.append(case["x"])
                    scores.append([case["attack"], case["other"]])
                    hits.append(case["result"] == 1)
                    groups.append(count)
                count += 1
    x, y, hit = [torch.tensor(a, dtype=torch.float32) for a in (xs, scores, hits)]
    if (
        not xs
        or not x.isfinite().all()
        or not torch.isin(y, torch.tensor([0.0, 0.5, 1.0])).all()
    ):
        raise ValueError("invalid or empty samples")
    print(split, count, len(xs), int(hit.sum()), flush=True)
    return x, y, hit, torch.tensor(groups)


def preference(y, selected):
    return torch.where(selected, y[:, 1], y[:, 0])


@torch.no_grad()
def metrics(net, data):
    x, y, hit, _ = data
    d, z, _, _ = net(x)
    error = (d - (y[:, 1] - y[:, 0])).square().mean()
    brier = (z.sigmoid() - hit).square().mean()
    return float(error), float(brier), float(preference(y, d > 0).mean())


def learned(net, data, dev, epochs, direct):
    x, y, hit, _ = data
    reward = y[:, 1] - y[:, 0]
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = None
    for epoch in range(1, epochs + 1):
        for ix in torch.randperm(len(x)).split(256):
            if direct:
                loss = torch.nn.functional.mse_loss(net(x[ix])[0], reward[ix])
            else:
                loss = net.objective(x[ix], reward[ix], hit[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
        score = metrics(net, dev)
        print(epoch, *score, flush=True)
        if best is None or score[0] < best[0]:
            best = score[0], epoch, deepcopy(net.state_dict())
    print("selected", best[:2])
    return {
        name: tensor.double().round(decimals=7).tolist()
        for name, tensor in best[2].items()
    }


@torch.no_grad()
def report(net, data, *, direct=False):
    x, y, _, _ = data
    d, z, _, _ = net(x)
    print("error,brier,score", *metrics(net, data))
    for name, use in (
        ("attack", torch.zeros_like(d, dtype=torch.bool)),
        ("other", torch.ones_like(d, dtype=torch.bool)),
        ("mine", x[:, 0] > 0.5),
        ("survival", z < 0),
        ("learned", d > 0),
    ):
        if direct and name == "survival":
            continue
        value = preference(y, use)
        diff = value - y[:, 0]
        print(
            name,
            int(use.sum()),
            float(value.sum()),
            float(value.mean()),
            int((diff > 0).sum()),
            int((diff < 0).sum()),
        )


def run(output, train, dev, epochs, direct):
    if epochs < 1:
        raise ValueError("training needs at least one epoch")
    torch.set_num_threads(1)
    torch.manual_seed(12304)
    seen = set()
    data = read(train, "train", seen)
    valid = read([dev], "dev", seen)
    weights = learned(Advantage(), data, valid, epochs, direct)
    report(restore(weights), valid, direct=direct)
    with output.open("x") as f:
        json.dump(weights, f, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("train", type=Path, nargs="+")
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument(
        "--direct", action="store_true", help="train on terminal returns alone"
    )
    run(**vars(p.parse_args()))
