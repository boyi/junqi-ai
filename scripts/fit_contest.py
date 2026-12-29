"""Compare conditional score prediction to direct regression and fixed rules."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from junqi.models.contest import WIDTH, Contest, mix
from junqi.training.storage import records, save


def samples(path):
    rows = list(records(path))
    return (
        torch.tensor([r["x"] for r in rows]),
        torch.tensor([r["p"] for r in rows]),
        torch.tensor([int(r["mine"]) for r in rows]),
        torch.tensor([r["scores"][1] - r["scores"][0] for r in rows]),
        torch.tensor([r["rank"] >= 7 for r in rows]),
    )


def learn(train, seed, conditional):
    x, p, mine, y, _ = train
    torch.manual_seed(seed)
    if conditional:
        model = Contest()
    else:
        x = torch.cat([x, p[:, None]], 1)
        model = nn.Sequential(
            nn.Linear(WIDTH + 1, 16), nn.SiLU(), nn.Linear(16, 1), nn.Tanh()
        )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(16):
        for idx in torch.randperm(len(y)).split(512):
            pred = model(x[idx])
            if conditional:
                pred = pred.gather(1, mine[idx, None])
            loss = (pred.flatten() - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval().requires_grad_(False)


def measure(pred, y):
    return {
        "mse": float((pred - y).square().mean()),
        "engineers": int((pred > 0).sum()),
        "gain": float(y[pred > 0].sum()),
        "strict": int((pred > 0.05).sum()),
        "strict_gain": float(y[pred > 0.05].sum()),
    }


def fit(data, out, seed):
    torch.set_num_threads(1)
    train = samples(data / "train.jsonl")
    net = learn(train, seed, True)
    direct = learn(train, seed, False)
    save(out, net.state_dict())
    _, _, mine, target, high = train
    rates = torch.stack([target[high & (mine == m)].mean() for m in (0, 1)])
    x, p, _, y, _ = samples(data / "valid.jsonl")
    mask = x[:, 0] > 0
    x, p, y = x[mask], p[mask], y[mask]
    print(
        json.dumps(
            {
                "train": len(target),
                "valid": len(mask),
                "senior": len(y),
                "rates": rates.tolist(),
                "officer": measure(torch.zeros_like(y), y),
                "engineer": float(y.sum()),
                "mine_only": measure(mix(rates, p), y),
                "direct": measure(direct(torch.cat([x, p[:, None]], 1)).flatten(), y),
                "conditional": measure(mix(net(x), p), y),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=75523)
    fit(**vars(p.parse_args()))
