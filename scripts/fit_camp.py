"""Fit a distribution over opponent observation, own continuation and terminal advantage."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, mse_loss, one_hot

from junqi.models.camp_value import SEEDS, ReplyValue, estimate, inputs, restore
from junqi.search.camp_reply import event_key
from junqi.training.storage import records
from scripts.afterstate_pairs import load
from scripts.fit_clearance import folds
from scripts.fit_intent import samples as original
from scripts.search_arena import identical

STEPS = (8, 16, 32, 64)


def labels(replies, events, old, category):
    key = event_key(events[1])
    indices = [k for k, r in enumerate(replies) if tuple(r["event"]) == key]
    if len(indices) != 1:
        raise ValueError("the public reply must occur exactly once")
    if category == 0:
        phase = 0
    elif category == 2:
        phase = 1
    else:
        phase = 2 if tuple(events[2][1:3]) == tuple(old) else 3
    return indices[0], phase


def samples(folder, split):
    x, y, z, names = original(folder, split)
    prior = records(folder / (split + "-intent.jsonl"))
    public = records(folder / (split + "-camp.jsonl"))
    outcomes = (r for r in records(folder / (split + ".jsonl")) if not r["blocked"])
    rows = []
    targets = []
    for a, c, p, r, o in zip(
        x.tolist(), z.tolist(), prior, public, outcomes, strict=True
    ):
        if not p["key"] == r["key"] == o["key"]:
            raise ValueError("out-of-order response data")
        rows.append((a + r["plan"], [(u["mass"], u["features"]) for u in r["replies"]]))
        targets.append(labels(r["replies"], o["line"]["events"], p["old"], c))
    index, phase = torch.tensor(targets).T
    return inputs(rows), index, phase, y, names


def objective(output, index, phase, y):
    ids = torch.arange(len(y))
    # The observed branch supplies supervised targets. The marginal critic
    # always sees the entire predicted distribution, even during training.
    expected = output.marginal()[2]
    return (
        0.15 * cross_entropy(output.replies, index)
        + 0.25 * cross_entropy(output.conditional[ids, index], phase)
        + mse_loss(output.points[ids, index, phase], y)
        + mse_loss(expected, y)
    )


def train(data, index, phase, y, steps, free):
    result = {k: [] for k in steps}
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = ReplyValue(free=free)
        net.mean.copy_(data.base.mean(0))
        net.scale.copy_(data.base.std(0, unbiased=False).clamp_min(0.15))
        opt = torch.optim.AdamW(net.parameters(), lr=0.012)
        for epoch in range(1, max(steps) + 1):
            opt.zero_grad()
            loss = objective(net(data), index, phase, y)
            if not torch.isfinite(loss):
                raise ValueError("training target contradicts reply projection")
            loss.backward()
            opt.step()
            if epoch in result:
                result[epoch].append(
                    {k: v.detach().clone() for k, v in net.state_dict().items()}
                )
    return result


def report(name, est, index, phase, y):
    q, p, values = est
    gain = values.mean(1)
    good = gain > 0
    brier = (p - one_hot(phase, 4)).square().sum(1).mean()
    cost = -q[torch.arange(len(y)), index].log().mean()
    print(
        name,
        len(y),
        "mse",
        round(float(mse_loss(gain, y)), 7),
        "brier",
        round(float(brier), 6),
        "nll",
        round(float(cost), 6),
        "reply",
        int((q.argmax(1) == index).sum()),
        "continuation",
        int((p.argmax(1) == phase).sum()),
        "positive",
        int(good.sum()),
        "net",
        float(y[good].sum()),
        flush=True,
    )


def fit(data, index, phase, y, names, *, free):
    preds = {
        k: (
            torch.empty_like(data.prior),
            torch.empty(len(y), 4),
            torch.empty(len(y), len(SEEDS)),
        )
        for k in STEPS
    }
    for held in folds(names):
        results = train(
            data.select(~held), index[~held], phase[~held], y[~held], STEPS, free
        )
        for k, states in results.items():
            est = estimate(restore(states, free=free), data.select(held))
            for out, values in zip(preds[k], est, strict=True):
                out[held] = values
        print("held", int(held.sum()), flush=True)
    for k, g in preds.items():
        report(k, g, index, phase, y)
    chosen = min(STEPS, key=lambda k: float(mse_loss(preds[k][2].mean(1), y)))
    print("steps", chosen, flush=True)
    return train(data, index, phase, y, (chosen,), free)[chosen]


def run(folder, output, verify, holdout, free):
    torch.set_num_threads(1)
    fit_set = samples(folder, "fit")
    states = fit(*fit_set, free=free)
    if verify:
        if not identical(states, load(output)):
            raise ValueError("response network changed")
    else:
        with output.open("xb") as f:
            torch.save(states, f)
    if holdout:
        data, index, phase, y, names = samples(folder, "valid")
        if set(names) & set(fit_set[-1]):
            raise ValueError("source reuse")
        est = estimate(restore(states, free=free), data)
        report("validation", est, index, phase, y)
        print(
            "original reply",
            int((data.prior.argmax(1) == index).sum()),
            round(float(cross_entropy(data.prior, index)), 6),
        )
        for k in range(4):
            used = phase == k
            print(
                k,
                int(used.sum()),
                float(y[used].sum()),
                round(float(est[1][:, k].mean()), 6),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--free", action="store_true")
    run(**vars(p.parse_args()))
