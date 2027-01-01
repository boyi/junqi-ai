"""Evaluate next actions, conditional rank forecasts, and senior officer losses."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, one_hot

from junqi.models import rival
from scripts.rival_fit import Table


def earlier():
    model = rival.Rival("basic")
    model.basic.load_state_dict(
        torch.load("experiments/reaction.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


def masks(x):
    target = (x[:, 35] * 12).round().long()
    rank = torch.arange(1, 11)
    # Higher ranks defeat the officer or exchange via a bomb. A same-rank
    # trade is not a loss here. Recaptures on later plies are not included.
    return (
        (target[:, None] >= 7)
        & (target[:, None] <= 9)
        & (rank[None, :] > target[:, None])
    )


def score(data, model, ids):
    z, logits, loc, m, x, group = data.batch(model, ids)
    y, r = m[:, 2], m[:, 3]
    rank = logits[loc]
    action = z.softmax(1)
    use = torch.isfinite(z)
    prob = action[use][:, None] * logits.softmax(1)
    danger = masks(x)
    exposure = (danger & (rival.priors(x) > 0)).any(1).int()
    p = torch.zeros(len(ids)).index_add_(0, group, (prob * danger).sum(1))
    feasible = torch.zeros(len(ids), dtype=torch.int).index_add_(0, group, exposure) > 0
    expected = danger[loc, r]
    if not torch.equal(
        expected,
        ((x[loc, 35] * 12).round() >= 7)
        & ((x[loc, 35] * 12).round() <= 9)
        & ((m[:, 5] == 1) | ((m[:, 5] == 3) & (r == 9))),
    ):
        raise ValueError("risk label disagrees with combat outcome")
    return torch.stack(
        (
            cross_entropy(z, y, reduction="none"),
            z.argmax(1) == y,
            (z.topk(min(3, z.size(1))).indices == y[:, None]).any(1),
            cross_entropy(rank, r, reduction="none"),
            rank.argmax(1) == r,
            (rank.softmax(1) - one_hot(r, 10)).square().sum(1),
            m[:, 4] == 0,
            feasible,
            p,
            expected,
            (p - expected.float()).square(),
        ),
        dim=1,
    )


@torch.no_grad()
def evaluate(data, model):
    return torch.cat(
        [score(data, model, ids) for ids in torch.arange(len(data.meta)).split(256)]
    ).double()


def report(folder, split, dev_only=False):
    torch.set_num_threads(1)
    data = Table(folder, split)
    print(split, len(data.games), len(data.meta))
    for mode in ("earlier", *rival.MODES):
        model = earlier() if mode == "earlier" else rival.load(folder, mode)
        a = evaluate(data, model)
        sel = a[(a[:, 6] > 0) & (a[:, 7] > 0)]
        alarm = sel[sel[:, 8] >= 0.4]

        def fmt(v):
            return [round(float(z), 5) for z in v]

        print(
            mode,
            "overall",
            fmt(a[:, :6].mean(0)),
            "quiet danger",
            len(sel),
            fmt(sel[:, 8:].mean(0)),
            "alarm",
            len(alarm),
            fmt(alarm[:, 8:].mean(0)) if len(alarm) else [],
            flush=True,
        )
        if dev_only:
            print(
                "alerts",
                [
                    (p, int((sel[:, 8] >= p).sum()), int(sel[sel[:, 8] >= p, 9].sum()))
                    for p in (0.15, 0.25, 0.4, 0.5, 0.65, 0.8)
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("splits", nargs="+")
    args = p.parse_args()
    for s in args.splits:
        report(args.folder, s, s == "dev")
