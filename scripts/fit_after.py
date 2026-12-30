"""Distil a frozen search policy, then refine within-position value differences."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.after_value import AfterValue
from junqi.search.after_score import WIDTH, restore, values
from junqi.training.storage import records


def dataset(folder, split):
    data = torch.from_numpy(
        np.concatenate(
            [np.load(p, allow_pickle=False) for p in sorted(folder.glob("*.npy"))]
        )
    )
    if data.shape[1] != WIDTH + 5 or not torch.isfinite(data).all():
        raise ValueError("invalid examples")
    train = data[:, 0] < split
    if not train.any() or train.all():
        raise ValueError("expected separate train and validation layouts")
    return data[train], data[~train]


def supervised(train, seed):
    torch.manual_seed(seed)
    x = train[:, 5:]
    y = train[:, 4].long()
    # Reduce the influence of long, repetitive endings.
    group = (train[:, 0] * 2 + train[:, 1]).long()
    w = torch.bincount(group)[group].float().rsqrt()
    w = w / w.mean()
    net = AfterValue(WIDTH)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.25))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(16):
        if epoch == 12:
            opt.param_groups[0]["lr"] = 0.001
        for idx in torch.randperm(len(x)).split(1024):
            opt.zero_grad()
            loss = F.cross_entropy(net(x[idx]), y[idx], reduction="none")
            (loss * w[idx]).mean().backward()
            opt.step()
    return net.eval()


def pairs(features, labels, extra):
    data = torch.load(features, map_location="cpu", weights_only=True)
    outcomes = []
    for key, z in zip(data["keys"], records(labels), strict=True):
        if any(z[k] != v for k, v in key.items()):
            raise ValueError("mismatched pair")
        outcomes.append([z["base"], z["line"]["score"]])
    for moves, path in zip(data["teachers"], extra, strict=True):
        teacher = json.loads(path.read_text())
        if moves != teacher["moves"]:
            raise ValueError("mismatched teacher actions")
        scores = [p["full"] for p in teacher["pairs"]]
        if len(scores) != 32:
            raise ValueError("incomplete teacher")
        outcomes.append(np.mean(scores, axis=0).tolist())
    x = data["features"]
    if x.shape != (len(outcomes), 2, 32, WIDTH + 1):
        raise ValueError("missing observation")
    y = torch.tensor(outcomes, dtype=torch.float32)
    if y.shape != (len(x), 2) or not ((0 <= y) & (y <= 1)).all():
        raise ValueError("invalid outcomes")
    return x, y


def tune(net, x, y):
    # All replicas of the same observer state use the same prediction.
    unique, idx = torch.unique(x.flatten(0, 2), dim=0, return_inverse=True)
    idx = idx.reshape(x.shape[:-1])

    def predict():
        return values(net, unique[:, None, :])[idx].mean(-1)

    prior = predict().detach()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0006)
    for _ in range(48):
        pred = predict()
        loss = F.mse_loss(pred.diff(dim=1), y.diff(dim=1))
        loss += 0.1 * F.mse_loss(pred, y) + 0.25 * F.mse_loss(pred, prior)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(nets, data):
    y = data[:, 4].float() / 2
    probs = torch.stack([m(data[:, 5:]).softmax(-1) for m in nets]).mean(0)
    pred = probs[:, 2] + 0.5 * probs[:, 1]
    print(
        "validation",
        len(y),
        "score mse",
        F.mse_loss(pred, y).item(),
        "accuracy",
        (probs.argmax(1) == data[:, 4]).float().mean().item(),
        flush=True,
    )


def save(nets, path):
    with path.open("xb") as stream:
        torch.save({"version": "093", "models": [m.state_dict() for m in nets]}, stream)


def main(folder, output, split, baseline, inputs, extra):
    torch.set_num_threads(1)
    train, valid = dataset(folder, split)
    print(
        "train valid",
        len(train),
        len(valid),
        "constant mse",
        ((valid[:, 4] / 2 - train[:, 4].mean() / 2) ** 2).mean().item(),
        flush=True,
    )
    if baseline:
        if not inputs:
            raise ValueError("missing pairs")
        x, y = pairs(*inputs, extra)
        nets = [tune(net, x, y) for net in restore(baseline)]
        print("training pairs", len(y))
    else:
        nets = []
        for seed in (93001, 93013, 93019):
            nets.append(supervised(train, seed))
            print("fit seed", seed, flush=True)
    evaluate(nets, valid)
    save(nets, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", required=True, type=int)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--inputs", type=Path, nargs=2)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    main(**vars(p.parse_args()))
