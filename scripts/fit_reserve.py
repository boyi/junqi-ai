"""Select one duration model on development MSE before whole-game tests."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from junqi.envs.game import bucket
from junqi.formation_pool import SPLITS
from junqi.models.reserve import OPENING, WIDTH, Duration, restore
from scripts.crossed_pairs import identity


def read(path, split, seen):
    xs, ys = [], []
    changed = count = 0
    with path.open() as f:
        for row in map(json.loads, f):
            b = row["board"]
            for half in (b[30:], [-r for r in b[:30][::-1]]):
                key = identity(half)
                if key in seen or bucket(half) not in SPLITS[split]:
                    raise ValueError("split or mirror overlap")
                seen.add(key)
            count += 1
            used = set()
            for c in row["cases"]:
                key = c["first"], c["side"]
                scores = c["scores"]
                if (
                    key in used
                    or any(k not in (0, 1) for k in key)
                    or not 0 <= c["t"] < OPENING
                    or (key[0] + c["t"]) % 2 != key[1]
                    or len(c["x"]) != WIDTH
                    or len(scores) != 3
                    or any(y not in (0, 0.5, 1) for y in scores)
                    or type(c["diverged"]) is not bool
                    or (not c["diverged"] and scores[1] != scores[2])
                ):
                    raise ValueError("bad rollout")
                used.add(key)
                changed += int(c["diverged"])
                xs.append(c["x"])
                ys.append(scores)
    x = torch.tensor(xs, dtype=torch.float32)
    if not xs or not x.isfinite().all():
        raise ValueError("invalid features")
    print(split, count, len(x), changed, flush=True)
    return x, torch.tensor(ys, dtype=torch.float32)


@torch.no_grad()
def report(net, data):
    x, y = data
    idx = net.options(x)
    print("choices", idx.bincount(minlength=3).tolist())
    for name, use in (
        ("now", torch.zeros_like(idx)),
        ("one", torch.ones_like(idx)),
        ("four", torch.full_like(idx, 2)),
        ("still", (x[:, 0] == 0).long() * 2),
        ("learned", idx),
    ):
        result = y.gather(1, use[:, None]).flatten()
        print(
            name,
            float(result.sum()),
            float(result.mean()),
            int((result > y[:, 0]).sum()),
            int((result < y[:, 0]).sum()),
            flush=True,
        )


def train(train, dev, output, epochs):
    if epochs <= 0:
        raise ValueError("empty training")
    torch.set_num_threads(1)
    torch.manual_seed(12404)
    seen = set()
    x, y = read(train, "train", seen)
    d, s = read(dev, "dev", seen)
    target = y[:, 1:] - y[:, :1]
    net = Duration()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = None
    for epoch in range(1, epochs + 1):
        for ids in torch.randperm(len(x)).split(256):
            loss = (net(x[ids]) - target[ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
        with torch.no_grad():
            err = float((net(d) - (s[:, 1:] - s[:, :1])).square().mean())
        if best is None or err < best[0]:
            best = err, epoch, deepcopy(net.state_dict())
        print(epoch, err, flush=True)
    print("selected", best[:2])
    state = {k: t.double().round(decimals=7).tolist() for k, t in best[2].items()}
    report(restore(state), (d, s))
    with output.open("x") as f:
        print(json.dumps(state, separators=(",", ":")), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("train", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=30)
    train(**vars(p.parse_args()))
