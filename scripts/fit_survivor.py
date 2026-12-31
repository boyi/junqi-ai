"""Learn a survivor posterior from legal, pre-decision observations only."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.survivor import Survivor, forecast, restore
from scripts.contact_stats import grouped_interval


def load(source):
    with np.load(source, allow_pickle=False) as z:
        x = torch.from_numpy(z["x"])
        key = torch.from_numpy(z["key"]).long()
        groups = int(z["groups"])
    if not len(key) or x.shape != (len(key), 56) or key.shape != (len(key), 8):
        raise ValueError("missing survivor observations")
    y = key[:, -1] - 2
    if not (
        torch.isfinite(x).all()
        and ((key[:, 0] >= 0) & (key[:, 0] < groups)).all()
        and ((y >= 0) & (y < 8)).all()
        and (x[torch.arange(len(key)), y] == 1).all()
        and torch.allclose(x[:, 8:16].sum(1), torch.ones(len(key)))
    ):
        raise ValueError("invalid rank, layout or features")
    return key, x, groups


def fit(x, y, seed):
    torch.manual_seed(seed)
    net = Survivor()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.015)
    for epoch in range(20):
        if epoch == 15:
            opt.param_groups[0]["lr"] = 0.0007
        for idx in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            loss = F.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            opt.step()
    return net.state_dict()


@torch.no_grad()
def evaluate(key, x, groups, nets, start):
    mask = key[:, 0] >= start
    key = key[mask]
    x = x[mask]
    if not len(x):
        raise ValueError("empty evaluation")
    truth = key[:, -1]
    rank = key[:, -2]
    losses = {}
    for label, p in (("061", x[:, 8:16]), ("098", forecast(nets, x))):
        loss = -p[torch.arange(len(p)), truth - 2].clamp_min(1e-10).log()
        losses[label] = loss
        miss = (truth > rank).float()
        prob = (p * (torch.arange(2, 10)[None, :] > rank[:, None])).sum(1)
        stronger = (x[:, 24:34] * (torch.arange(1, 11)[None, :] > rank[:, None])).any(1)
        for tag, used in (
            ("all", torch.ones(len(x), dtype=torch.bool)),
            ("other", stronger),
        ):
            if not used.any():
                continue
            print(
                label,
                tag,
                "n",
                int(used.sum()),
                "log",
                round(float(loss[used].mean()), 6),
                "accuracy",
                round(float((p[used].argmax(1) + 2 == truth[used]).float().mean()), 5),
                "lost",
                int(miss[used].sum()),
                "low",
                int(miss[used & (prob < 0.1)].sum()),
                "brier",
                round(float((prob[used] - miss[used]).square().mean()), 6),
            )
    print(
        "098-061",
        grouped_interval(
            key[:, 0].numpy() - start,
            (losses["098"] - losses["061"]).numpy(),
            groups - start,
        ),
    )


def run(source, output, split, check):
    torch.set_num_threads(1)
    key, x, groups = load(source)
    if check:
        states = torch.load(output, weights_only=True, map_location="cpu")
        start = 0 if split is None else split
    else:
        start = 7040 if split is None else split
        mask = key[:, 0] < start
        if not (0 < start < groups and mask.any() and (~mask).any()):
            raise ValueError("need disjoint train and test layouts")
        print("fit", start, int(mask.sum()), flush=True)
        states = []
        for seed in (81098, 81099, 81100):
            states.append(fit(x[mask], key[mask, -1] - 2, seed))
            print(seed, flush=True)
        with output.open("xb") as f:
            torch.save(states, f)
    if not 0 <= start < groups:
        raise ValueError("invalid split")
    evaluate(key, x, groups, restore(states), start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=int)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
