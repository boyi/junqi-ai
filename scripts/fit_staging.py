"""Pretrain the event distribution and adapt it to search players."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models.staging import TYPES, Contact, outcomes


def category(y):
    return torch.where(y > 0, (y - 1) % TYPES + 1, 0)


def objective(logits, y):
    probabilities = outcomes(logits)
    target = category(y)
    return F.cross_entropy(logits, y) + F.nll_loss(
        probabilities.clamp_min(1e-9).log(), target
    )


@torch.no_grad()
def report(prob, y):
    labels = F.one_hot(category(y), 5).float()
    low = prob[:, 1:3].sum(1)
    small = labels[:, 1:3].sum(1)
    gate = low >= 0.5
    return {
        "brier": (prob - labels).square().sum(1).mean().item(),
        "low": (low - small).square().mean().item(),
        "count": int(gate.sum()),
        "actual": int(small[gate].sum()),
        "high": int(labels[gate, 3].sum()),
        "expected": round(low.sum().item(), 3),
    }


def train(folder, out):
    torch.set_num_threads(1)
    torch.manual_seed(70101)
    train, valid, fast = [
        torch.load(folder / (name + ".pt"), weights_only=True, map_location="cpu")
        for name in ("train", "valid", "fast")
    ]
    x, y = valid
    prior = F.one_hot(category(train[1]), 5).float().mean(0).expand(len(x), 5)
    print("constant", report(prior, y))
    model = Contact()
    choice = None
    for phase, data, epochs, rate in [
        ("fast", fast, 24, 0.006),
        ("search", train, 20, 0.001),
    ]:
        inputs, truth = data
        opt = torch.optim.AdamW(model.parameters(), lr=rate)
        for epoch in range(1, epochs + 1):
            model.train()
            for idx in torch.randperm(len(inputs)).split(128):
                loss = objective(model(inputs[idx]), truth[idx])
                if not loss.isfinite():
                    raise ValueError("non-finite training loss")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                result = report(outcomes(model(x)), y)
            print(phase, epoch, result, flush=True)
            if (phase == "search" or epoch == epochs) and (
                choice is None or result["brier"] < choice[0]
            ):
                choice = result["brier"], phase, epoch, deepcopy(model.state_dict())
    print("selected", *choice[:3])
    with out.open("xb") as f:
        torch.save(choice[-1], f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    train(**vars(p.parse_args()))
