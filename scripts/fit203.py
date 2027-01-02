"""Fit only on opportunities, select regularization on an independent cohort."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models import battle202
from junqi.models.reply_rate import Estimate, load
from junqi.models.retaliation203 import WIDTH
from scripts.fit200 import FILES

PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)


def split(a):
    n = len(FILES) - 1
    if (
        a.ndim != 2
        or a.shape[1] != WIDTH + 4
        or not np.isfinite(a).all()
        or set(a[:, 0]) != set(range(n + 1))
        or FILES[n] != "181/base"
        or not np.isin(a[:, 1], [0, 1, 2, 3]).all()
        or not np.isin(a[:, 2], [0, 1, 2]).all()
        or ((a[:, 1] != 1) & (a[:, 2] != 0)).any()
        or ((a[:, 1] == 1) & (a[:, 3] <= 0)).any()
        or (a[:, 3] > 1).any()
        or (a[:, 3] < 0).any()
    ):
        raise ValueError("bad labels or incomplete archive")
    for mask in (a[:, 0] < n, a[:, 0] == n):
        rows = a[mask & (a[:, 1] == 1)]
        y = torch.from_numpy((rows[:, 2] > 0).astype(np.float64))
        if y.unique().numel() != 2:
            raise ValueError("need both kinds of reply")
        print(
            "contacts",
            int(mask.sum()),
            "opportunities",
            len(rows),
            "replies",
            np.bincount(rows[:, 2].astype(int)).tolist(),
        )
        yield torch.from_numpy(rows[:, 4:]), y


def fit(x, y, width, penalty):
    coef = torch.zeros(width, dtype=x.dtype, requires_grad=True)
    bias = torch.logit(y.mean()).requires_grad_()
    opt = torch.optim.LBFGS((coef, bias), max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        z = x[:, :width] @ coef + bias
        value = (
            F.binary_cross_entropy_with_logits(z, y, reduction="sum")
            + penalty * coef.square().sum() / 2
        )
        value.backward()
        return value

    opt.step(loss)
    return Estimate(
        y.mean().item(), bias.item(), tuple(coef.tolist() + [0.0] * (WIDTH - width))
    )


def score(model, dev):
    x, y = dev
    p = torch.tensor([model.conditional([1.0, *r]) for r in x.tolist()], dtype=x.dtype)
    return F.binary_cross_entropy(p, y).item()


def train(a):
    torch.set_num_threads(1)
    (x, y), dev = split(a)
    base = Estimate(y.mean().item(), 0.0, (0.0,) * WIDTH)
    print(
        "constant",
        base.constant,
        F.binary_cross_entropy(torch.full_like(dev[1], base.constant), dev[1]).item(),
    )
    results = {}
    for name, width in (("contact", battle202.WIDTH), ("context", WIDTH)):
        fits = []
        for strength in PENALTIES:
            model = fit(x, y, width, strength)
            value = score(model, dev)
            print(name, strength, value, flush=True)
            fits.append((value, strength, model))
        value, strength, best = min(fits)
        print("selected", name, strength, value)
        results[name] = asdict(best)
        if score(load(results[name]), dev) != value:
            raise ValueError("different checkpoint")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = train(np.load(a.samples, allow_pickle=False))
    with a.output.open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
