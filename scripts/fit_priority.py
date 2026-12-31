"""Train on paired, one-reply exchange labels. Keep layouts together."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.envs.game import CAMPS
from junqi.models.ambush import WIDTH
from junqi.models.policy import load_actor
from junqi.models.priority import Priority, infer, load

SEEDS = (104101, 104201, 104301)


def targets(u, v, c):
    # One adverse response, only along the attacked square or against the
    # officer which could have attacked instead. No terminal information.
    if not (
        torch.equal(u[:, :4], v[:, :4])
        and torch.equal(u[:, 5], v[:, 5])
        and torch.equal(u[:, 8], v[:, 8])
    ):
        raise ValueError("expected attacks on the same piece in one position")

    def exchange(a, b):
        r = a[:, 6].long()
        x = a[:, 8].long()
        y = a[:, 9].long()
        other = b[:, 6].long()
        fee = (c[r] - c[y] * ((y == 10) | (y == r))).clamp_min(0)
        reply = (x < r) & (y >= r)
        camp = torch.tensor([int(k) in CAMPS for k in b[:, 4]])
        # If the defender survives our attack, it may take the officer left
        # behind on the same attack lane. Never count both replies.
        follow = (x > r) & (x > other) & (x < 10) & ~camp
        return (
            c[x] * ((x <= r) | (x == 10))
            - c[r] * (x >= r)
            - fee * reply
            - c[other] * follow
        )

    return exchange(v, u) - exchange(u, v)


def data(path):
    with np.load(path, allow_pickle=False) as z:
        rows = torch.from_numpy(z["rows"])
        groups = int(z["groups"])
    if (
        rows.ndim != 2
        or rows.shape[1] != 10 + WIDTH
        or not torch.isfinite(rows).all()
        or not ((rows[:, 0] >= 0) & (rows[:, 0] < groups)).all()
    ):
        raise ValueError("invalid contact rows")
    pairs = defaultdict(list)
    for idx, row in enumerate(rows[:, :4].long().tolist()):
        pairs[tuple(row)].append(idx)
    rank = rows[:, 6].tolist()
    jobs = [
        (i, j)
        for ks in pairs.values()
        for i in ks
        if rank[i] >= 7
        for j in ks
        if rank[j] <= 6
    ]
    if not jobs:
        raise ValueError("no pairs")
    old, other = map(list, zip(*jobs))
    return rows[old], rows[other], groups


def train(a, b, y, seed):
    torch.manual_seed(seed)
    model = Priority()
    features = torch.cat([a, b])
    model.mu.copy_(features.mean(0))
    model.sd.copy_(features.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    cls = 1 + (y > 0.001).long() - (y < -0.001).long()
    for epoch in range(15):
        if epoch == 12:
            opt.param_groups[0]["lr"] = 0.0005
        for k in torch.randperm(len(y)).split(384):
            pred, val = model(a[k], b[k])
            loss = F.cross_entropy(pred, cls[k]) + 3 * F.mse_loss(val, y[k])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
    return model.state_dict()


def run(base, source, output, train_count):
    torch.set_num_threads(1)
    old, alt, groups = data(source)
    c = torch.tensor(load_actor(base).search.material)
    target = targets(old, alt, c)
    if not 0 <= train_count <= groups:
        raise ValueError("invalid split")
    hist = old[:, 0] < train_count
    # The first ten fields contain keys, action / played flag and referee labels.
    a = old[:, 10:]
    b = alt[:, 10:]
    if train_count:
        if hist.sum() < 2:
            raise ValueError("missing train pairs")
        states = [train(a[hist], b[hist], target[hist], seed) for seed in SEEDS]
        with output.open("xb") as f:
            torch.save(states, f)
    nets = load(output)
    p, v = infer(nets, a, b)
    q, w = infer(nets, b, a)
    if not (
        torch.allclose(p, q.flip(1), atol=1.0e-6) and torch.allclose(w, -v, atol=1.0e-6)
    ):
        raise ValueError("asymmetric comparison")
    print("pairs", len(a), "train", int(hist.sum()))
    for name, mask in (("fit", hist), ("held", ~hist)):
        for group in (mask, mask & (old[:, 7] == 1)):
            ch = (p[:, 2] >= 0.50) & (v >= 0.04) & group
            if group.any():
                print(
                    name,
                    int(group.sum()),
                    "played",
                    int(old[group, 7].sum()),
                    "selected",
                    int(ch.sum()),
                    "better equal worse",
                    *[
                        int(k[ch].sum())
                        for k in [target > 0.001, abs(target) <= 0.001, target < -0.001]
                    ],
                    "value",
                    float(target[ch].sum()),
                    "layouts",
                    len(set(old[ch, 0].tolist())),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "source", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--train-count",
        type=int,
        default=0,
        help="first N layouts for fitting, zero only evaluates",
    )
    run(**vars(p.parse_args()))
