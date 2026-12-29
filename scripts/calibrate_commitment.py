"""Adjust marginal outcome frequencies on entries selected by the deployed policy."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from junqi.models.commitment import Commitment, forecast
from junqi.models.formation import restore_into
from junqi.training.storage import records
from scripts.fit_commitment import difference
from scripts.pursuit_pairs import load


def fit(net, x, events, gain):
    if (
        x.ndim != 2
        or not len(x)
        or events.ndim != 1
        or not torch.isfinite(x).all()
        or not ((events >= 0) & (events < 4)).all()
        or x.shape[0] != len(events)
        or events.shape != gain.shape
        or not torch.isfinite(gain).all()
        or not (gain.abs() <= 1).all()
        or not ((x[:, 0] >= 0) & (x[:, 0] < 0.8)).all()
    ):
        raise ValueError("expected eligible paired examples")
    net.eval().requires_grad_(False)
    logits, delta = net(x)
    if logits is not None:
        # Offset the response log odds without fitting any new board features.
        bias = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([bias], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = (
                F.cross_entropy(logits.double() + bias, events, reduction="sum")
                + bias.square().sum() / 2
            )
            loss.backward()
            return loss

        opt.step(closure)
        net.event.bias.add_(bias.detach().float())
        logits, _ = net(x)
    # Increasing the tilt monotonically increases the expected gain.
    values = torch.linspace(-1.0, 1.0, 5)
    target = gain.mean().item()
    lo, hi = -24.0, 24.0
    for _ in range(50):
        mid = (lo + hi) / 2
        pred = forecast(logits, delta + mid * values)
        if difference(pred).mean().item() < target:
            lo = mid
        else:
            hi = mid
    net.delta.bias.view(-1, 5).add_(values * ((lo + hi) / 2))
    return net


def calibrate(path, weights, out, direct):
    torch.set_num_threads(1)
    rows = list(records(path))
    if not rows:
        raise ValueError("no selected decisions")
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    y = torch.tensor([r["outcome"] for r in rows])
    gain = torch.tensor(
        [r["scores"][1] - r["scores"][0] for r in rows], dtype=torch.float32
    )
    net = restore_into(Commitment(direct=direct), load(weights))
    before = difference(forecast(*net(x))).mean().item()
    fit(net, x, y, gain)
    after = difference(forecast(*net(x))).mean().item()
    print(
        "selected",
        len(rows),
        "scores",
        gain.mean().item(),
        "before",
        before,
        "after",
        after,
    )
    with out.open("xb") as f:
        torch.save(net.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["path", "weights", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--direct", action="store_true")
    calibrate(**vars(p.parse_args()))
