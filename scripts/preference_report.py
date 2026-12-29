"""Paired validation on archived armies, independently of the policy gates."""

import argparse
from pathlib import Path

import torch

from junqi.models.preference import restore
from junqi.models.swing import restore as swing
from scripts.afterstate_pairs import load
from scripts.fit_preferences import MODES, pairs


def models(weights, control):
    return {
        **{
            name: swing(load(control / (name + ".pt")))
            for name in ("absolute", "relative")
        },
        **{name: restore(load(weights / (name + ".pt"))) for name in MODES},
    }


def measure(pred, y, groups):
    """Target is terminal advantage over holding in the same hidden world."""
    left, right, _ = pairs(groups)
    delta = y[left] - y[right]
    order = pred[left] - pred[right]
    correct = ((order * delta).sign() + 1) / 2
    distinct = delta != 0
    if not len(pred) or not torch.isfinite(pred).all():
        raise ValueError("expected finite values")
    chosen = 0
    net = 0.0
    best = 0.0
    wins = 0.0
    for g in groups.unique_consecutive():
        ids = torch.where(groups == g)[0]
        i = ids[pred[ids].argmax()]
        best += max(0.0, y[ids].max().item())
        wins += y[i].item()
        if pred[i] > 0:
            chosen += 1
            net += y[i].item()
    return {
        "mse": round((pred - y).square().mean().item(), 6),
        "contrast": round((order - delta).square().mean().item(), 6)
        if len(left)
        else None,
        "correct": correct[distinct].sum().item(),
        "different": int(distinct.sum()),
        "attack_only": wins,
        "chosen": chosen,
        "gain": net,
        "regret": best - net,
    }


def report(label, pred, y, groups):
    left, right, _ = pairs(groups)
    diff = y[left] - y[right]
    flip = (
        (diff.max(1).values > 0) & (diff.min(1).values < 0)
        if len(left)
        else torch.empty(0)
    )
    print(
        label,
        "positions",
        len(groups.unique()),
        "contacts",
        len(y),
        "pairs",
        len(left),
        "reversals",
        int(flip.sum()),
    )
    for name, x in pred.items():
        print(label, name, measure(x, y[:, 0], groups))


def run(data, weights, control):
    torch.set_num_threads(1)
    x, p, y, _, clock, g, _ = load(data)
    pred = {
        k: model.estimate(x, p)[:, 0] for k, model in models(weights, control).items()
    }
    pred["quiet"] = torch.zeros_like(pred["rank"])
    for name, ids in [
        ("all", clock >= 0),
        ("early", clock < 48),
        ("late", clock >= 48),
    ]:
        report(name, {k: r[ids] for k, r in pred.items()}, y[ids, :, 1], g[ids])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("data", "weights", "control"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
