"""Fit the complete rear deployment and the odds of hitting a reachable mine."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.models.formation import MIRROR
from junqi.models.shield import STATIC, Shield
from junqi.search.joint import LAYOUTS, MINES, SHIELD


def read(path, static):
    x, mask, query, y, _phases, counts = torch.load(
        path, map_location="cpu", weights_only=True
    )
    if not mask.gather(1, y[:, None]).all() or not query.any(1).all():
        raise ValueError("invalid targets")
    if static:
        x[:, :, STATIC:] = 0
    return (x, mask, query, y), counts


def log_prior(counts):
    """Smooth on all legal formations and tie mirrored pairs exactly."""
    reflected = [
        LAYOUTS.index((MIRROR[f], *sorted(MIRROR[i] for i in mines)))
        for f, *mines in LAYOUTS
    ]
    mass = 1 + counts + counts[reflected]
    return (mass / mass.sum()).log()


def errors(scores, query, y):
    p = scores.softmax(1)
    diff = ((p @ MINES) - MINES[y]).square()
    mine = (diff * query).sum() / query.sum()
    shield = (p @ SHIELD - SHIELD[y]).square().mean()
    ce = cross_entropy(scores, y)
    return ce + 3 * mine + shield, ce, mine, shield


@torch.no_grad()
def metrics(net, data):
    x, mask, query, y = data
    net.eval()
    z = torch.cat(
        [net(a, b) for a, b in zip(x.split(512), mask.split(512), strict=True)]
    )
    return tuple(round(float(t), 8) for t in errors(z, query, y))


def fit(net, train, valid, epochs, lr):
    x, mask, query, y = train
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    best, at, state = metrics(net, valid), 0, deepcopy(net.state_dict())
    print(0, *best, flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        for k in torch.randperm(len(x)).split(512):
            opt.zero_grad(set_to_none=True)
            loss = errors(net(x[k], mask[k]), query[k], y[k])[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        result = metrics(net, valid)
        print(epoch, *result, flush=True)
        if result[0] < best[0]:
            best, at, state = result, epoch, deepcopy(net.state_dict())
    net.load_state_dict(state)
    print("selected", at, *best, flush=True)


def train(fast, fine, out, seed, static):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Shield()
    for name, folder, epochs, lr in (
        ("fast", fast, 10, 0.003),
        ("search", fine, 12, 0.0007),
    ):
        samples, counts = read(folder / "train.pt", static)
        valid, _ = read(folder / "valid.pt", static)
        if name == "fast":
            net.prior.copy_(log_prior(counts))
        print(name, len(samples[0]), len(valid[0]), flush=True)
        fit(net, samples, valid, epochs, lr)
    with out.open("xb") as f:
        torch.save(net.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("fast", "fine", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=77021)
    p.add_argument(
        "--static",
        action="store_true",
        help="ablate all features beyond hard rank constraints",
    )
    train(**vars(p.parse_args()))
