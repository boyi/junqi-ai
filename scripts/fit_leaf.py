"""Fit colour-symmetric outcome and four-ply loss estimates on the same leaves."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from junqi.models.leaf import GLOBAL, STATIC, Continuation, restore
from junqi.models.policy import load_actor
from junqi.training.storage import save


def data(path):
    x, board, win, loss = torch.load(path, map_location="cpu", weights_only=True)
    return x.float(), board.long(), win, loss.float()


def metrics(pred, win):
    return {
        "brier": (pred.sigmoid() - win).square().mean().item(),
        "ce": bce(pred, win).item(),
    }


@torch.no_grad()
def benchmark(base, valid):
    x, b, y, z = valid
    search = load_actor(base).search
    for name, net, features in (
        ("root", search.value, b),
        ("047", search.outcome, x[:, :, :GLOBAL]),
    ):
        pred = torch.cat([net(t) for t in features.split(4096)])
        print(json.dumps({"name": name, **metrics(pred, y)}), flush=True)
    print(json.dumps({"loss_frequency": z.mean((0, 1)).tolist()}), flush=True)


@torch.no_grad()
def assess(model, valid):
    x, _, y, z = valid
    value, loss = zip(*(model(t) for t in x.split(4096)), strict=True)
    error = (torch.cat(loss).sigmoid() - z).square().mean((0, 1))
    return {**metrics(torch.cat(value), y), "short_brier": error.tolist()}


def train(train_set, valid, epochs, static, seed):
    torch.manual_seed(seed)
    x, _, y, z = train_set
    if static:
        x[:, :, STATIC:] = 0
    net = Continuation()
    if static:
        with torch.no_grad():
            net.embed[0].weight[:, STATIC:] = 0
    net.mean.copy_(x.mean((0, 1)))
    net.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(0.25))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for i in torch.randperm(len(x)).split(2048):
            opt.zero_grad()
            pred, risks = net(x[i])
            loss = bce(pred, y[i]) + 0.35 * bce(risks, z[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        score = assess(net, valid)
        print(json.dumps({"static": static, "epoch": epoch, **score}), flush=True)
        if score["brier"] < best:
            best = score["brier"]
            chosen = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return restore(chosen)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--static", action="store_true")
    p.add_argument("--seed", type=int, default=61512)
    args = p.parse_args()
    if args.output.exists() or args.epochs < 1:
        raise ValueError("new output and positive epochs required")
    torch.set_num_threads(1)
    valid = data(args.data / "valid.pt")
    benchmark(args.base, valid)
    net = train(
        data(args.data / "train.pt"), valid, args.epochs, args.static, args.seed
    )
    save(args.output, net.state_dict())
    print(
        json.dumps(
            {
                "chosen": assess(net, valid),
                "parameters": sum(p.numel() for p in net.parameters()),
            }
        )
    )
