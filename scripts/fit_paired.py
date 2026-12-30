"""Predict terminal points of both alternatives, using only pre-action rollouts."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import mse_loss

from junqi.models.paired_value import (
    SEEDS,
    VARIANTS,
    PairedValue,
    encode,
    mask,
    restore,
    tensors,
)
from junqi.search.paired_reply import Pair, Route
from junqi.training.storage import records
from scripts.afterstate_pairs import load
from scripts.fit_clearance import folds
from scripts.fit_clearance import samples as returns
from scripts.intent_rows import contexts
from scripts.search_arena import identical

STEPS = (8, 16, 32, 64, 128)


def samples(folder, split):
    x, gain, sources = returns(folder, split)
    jobs = contexts(folder, split)
    outcomes = (r for r in records(folder / (split + ".jsonl")) if not r["blocked"])
    simulations = records(folder / (split + "-pairs.jsonl"))
    inputs = []
    labels = []
    for context, job, z, out in zip(
        x.tolist(), jobs, simulations, outcomes, strict=True
    ):
        key, _, old, m, j = job
        if (
            key != z["key"]
            or key != out["key"]
            or old != tuple(z["old"])
            or m != tuple(z["move"])
            or j != z["target"]
        ):
            raise ValueError("misaligned response labels")
        pairs = tuple(Pair(Route(**p["left"]), Route(**p["right"])) for p in z["pairs"])
        inputs.append(encode(context, pairs))
        labels.append([out["base"], out["line"]["score"]])
    y = torch.tensor(labels, dtype=torch.float32)
    if not torch.equal(y[:, 1] - y[:, 0], gain.float()):
        raise ValueError("score orientation mismatch")
    return *tensors(x.tolist(), inputs), y, sources


def delta(y):
    return y[..., 1] - y[..., 0]


def train(x, b, y, steps):
    result = {n: [] for n in steps}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = PairedValue()
        net.mean.copy_(x.mean(0))
        net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.15))
        opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.02)
        for n in range(1, max(steps) + 1):
            out = net(x, b)
            loss = mse_loss(delta(out), delta(y)) + 0.5 * mse_loss(out, y)
            if not torch.isfinite(loss):
                raise ValueError("invalid objective")
            opt.zero_grad()
            loss.backward()
            opt.step()
            if n in result:
                result[n].append(
                    {k: v.detach().clone() for k, v in net.state_dict().items()}
                )
    return result


@torch.no_grad()
def estimate(states, x, b):
    out = []
    for state in states:
        net = PairedValue()
        net.load_state_dict(state)
        out.append(net(x, b))
    return torch.stack(out, 1)


def metrics(tag, out, y):
    mean = out.mean(1)
    pred = delta(mean)
    target = delta(y)
    mse = float(mse_loss(pred, target))
    print(
        tag,
        len(target),
        "mse",
        round(mse, 7),
        "points",
        round(float(mse_loss(mean, y)), 7),
        end=" ",
    )
    for good in [pred > 0, delta(out).min(1).values > 0, delta(out).max(1).values <= 0]:
        print(int(good.sum()), float(target[good].sum()), end=" ")
    print(flush=True)
    return mse


def fit(tag, data):
    x, b, y, sources = data
    b = mask(b, tag)
    outputs = {n: torch.empty(len(y), len(SEEDS), 2) for n in STEPS}
    for held in folds(sources):
        states = train(x[~held], b[~held], y[~held], STEPS)
        for step, group in states.items():
            outputs[step][held] = estimate(group, x[held], b[held])
    _, best = min((metrics(f"{tag} {n}", out, y), n) for n, out in outputs.items())
    print(tag, "selected", best)
    return train(x, b, y, (best,))[best]


def run(folder, output, holdout, verify):
    torch.set_num_threads(1)
    data = samples(folder, "fit")
    states = {tag: fit(tag, data) for tag in VARIANTS}
    restore(states)
    if verify:
        if not identical(states, load(output)):
            raise ValueError("different parameters")
    else:
        with output.open("xb") as f:
            torch.save(states, f)
    if holdout:
        x, b, y, sources = samples(folder, "valid")
        if set(sources) & set(data[-1]):
            raise ValueError("overlap")
        for tag, group in states.items():
            metrics("valid " + tag, estimate(group, x, mask(b, tag)), y)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
