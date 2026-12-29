"""Refit a posterior on contact offers and the observed policy's actual battles."""

import argparse
from pathlib import Path

import torch

from junqi.models.engagement import CONTACT, Engagement, outcomes

EVENTS = outcomes()


def terms(p, x, y, taken):
    target = p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    logloss = -target.clamp_min(1e-8).log()
    live = x[..., 12]
    offers = x[..., CONTACT]
    prediction = (p @ EVENTS.flatten(1)).unflatten(-1, (10, 3))
    difference = (prediction - EVENTS[y]).square().sum(-1)
    return torch.stack(
        [
            (logloss * (0.15 + live)).sum(),
            (0.15 + live).sum(),
            (logloss * live).sum(),
            live.sum(),
            (difference * offers).sum(),
            offers.sum(),
            (difference * taken).sum(),
            taken.sum(),
        ]
    )


def metrics(t):
    total = t[::2]
    n = t[1::2]
    return total / n.clamp_min(1)


def objective(parts, played):
    rank, _, all_battles, actual = metrics(parts)
    return rank + all_battles + (actual if played else 0)


@torch.no_grad()
def validate(model, valid):
    model.eval()
    sums = []
    for x, y, taken in zip(*(d.split(512) for d in valid), strict=True):
        p = model(x)
        sums.append(terms(p, x, y, taken))
    return torch.stack(sums).sum(0)


def split(folder, name):
    return torch.load(folder / (name + ".pt"), weights_only=True, map_location="cpu")


def train(folder, out, epochs, warm, ignore_played):
    if epochs < 1 or out.exists():
        raise ValueError("positive epochs and fresh output required")
    torch.manual_seed(610171)
    torch.set_num_threads(1)
    model = Engagement()
    if warm:
        model.load_state_dict(torch.load(warm, weights_only=True, map_location="cpu"))
    data, dev = split(folder, "train"), split(folder, "valid")
    print("counts", len(data[0]), len(dev[0]), flush=True)
    for name, fn in [
        ("prior", lambda x: x[..., -12:]),
        ("declined", lambda x: x[..., -24:-12]),
        ("start", model),
    ]:
        if name != "start":
            parts = torch.stack(
                [
                    terms(fn(b[0]), *b)
                    for b in zip(*(d.split(512) for d in dev), strict=True)
                ]
            ).sum(0)
        else:
            parts = validate(model, dev)
        print(name, metrics(parts).tolist(), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002 if warm else 0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(data[0])).split(256):
            x, y, taken = (d[ids] for d in data)
            loss = objective(terms(model(x), x, y, taken), not ignore_played)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            opt.step()
        scheduler.step()
        result = validate(model, dev)
        score = objective(result, not ignore_played).item()
        if score < best:
            torch.save(model.state_dict(), out)
            best = score
        print(epoch + 1, metrics(result).tolist(), score, best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--warm", type=Path)
    parser.add_argument("--ignore-played", action="store_true")
    train(**vars(parser.parse_args()))
