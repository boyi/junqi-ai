"""Fit paired outcome heads, selecting checkpoints by held-out score errors."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from junqi.models.commitment import SIZE, Commitment, forecast
from junqi.training.storage import records


def data(folders, name):
    x, event, gain = [], [], []
    for folder in folders:
        for r in records(folder / (name + ".jsonl")):
            a, b = r["scores"]
            if (
                a not in (0, 0.5, 1)
                or b not in (0, 0.5, 1)
                or r["outcome"] not in range(4)
            ):
                raise ValueError("invalid paired labels")
            x.append(r["x"])
            gain.append(int(2 + 2 * (b - a)))
            event.append(r["outcome"])
    x = torch.tensor(x, dtype=torch.float32)
    if not len(x) or x.shape[1:] != (SIZE,) or not x.isfinite().all():
        raise ValueError("invalid public features")
    return x, torch.tensor(event), torch.tensor(gain)


def loss(pred, event, gain):
    """Supervise the realized branch. Unknown outcomes stay latent at inference."""
    events, delta = pred
    if events is None:
        return F.cross_entropy(delta, gain)
    actual = delta[torch.arange(len(event)), event]
    marginal = forecast(events, delta)
    return (
        F.cross_entropy(events, event)
        + F.cross_entropy(actual, gain)
        + F.nll_loss(marginal.clamp_min(1e-8).log(), gain)
    )


def difference(probs):
    return (probs[:, 4] - probs[:, 0]) + 0.5 * (probs[:, 3] - probs[:, 1])


@torch.no_grad()
def metrics(model, sample):
    x, label, y = sample
    event, delta = model(x)
    p = forecast(event, delta)
    actual = (y - 2) / 2
    pred = difference(p)
    mse = (pred - actual).square().mean()
    brier = (p - F.one_hot(y, 5)).square().sum(1).mean()
    outcomes = None
    if event is not None:
        outcomes = (
            (event.softmax(1) - F.one_hot(label, 4)).square().sum(1).mean().item()
        )
    return mse.item(), brier.item(), outcomes


def train(folders, out, epochs, direct):
    if out.exists() or epochs < 1:
        raise ValueError("fresh output and positive epoch count required")
    torch.set_num_threads(1)
    torch.manual_seed(62091)
    fit = data(folders, "train")
    dev = data(folders, "valid")
    print("counts", len(fit[0]), len(dev[0]), flush=True)
    model = Commitment(direct=direct)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ii in torch.randperm(len(fit[0])).split(256):
            x, event, gain = (t[ii] for t in fit)
            objective = loss(model(x), event, gain)
            opt.zero_grad()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        scheduler.step()
        model.eval()
        mse, brier, reply = metrics(model, dev)
        criterion = mse + brier
        if criterion < best:
            torch.save(model.state_dict(), out)
            best = criterion
        print(epoch + 1, mse, brier, reply, criterion, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--direct", action="store_true")
    p.add_argument("--epochs", type=int, default=18)
    train(**vars(p.parse_args()))
