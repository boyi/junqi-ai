"""Fit a distribution over all physically possible flag and three-mine patterns."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.models.army import Army
from junqi.models.formation import Formation, restore_into
from junqi.search.joint import MINES, SHIELD
from junqi.training.storage import save


def read(path, *, army=False):
    x, allowed, targets, y = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not allowed.gather(1, y[:, None]).all()
        or not targets.any()
        or (not army and not targets.any(1).all())
    ):
        raise ValueError("incompatible training labels or empty attack set")
    return x, allowed, targets, y


@torch.no_grad()
def metrics(net, data):
    x, allowed, targets, y = data
    scores = torch.cat(
        [net(a, b) for a, b in zip(x.split(1024), allowed.split(1024), strict=True)]
    )
    p = scores.softmax(1)
    pred = (p @ MINES)[targets]
    truth = MINES[y][targets]
    report = {
        "ce": cross_entropy(scores, y).item(),
        "shield": (p @ SHIELD - SHIELD[y]).square().mean().item(),
        "mine": (pred - truth).square().mean().item(),
        "targets": len(pred),
        "mines": int(truth.sum()),
        "expected": pred.sum().item(),
    }

    end = ~targets.any(1)
    if end.any():
        report["final_shield"] = (
            (p[end] @ SHIELD - SHIELD[y[end]]).square().mean().item()
        )
        report["final_games"] = int(end.sum()) // 2
    return report


def train(train_data, valid_data, *, static, seed, epochs, army=False):
    torch.manual_seed(seed)
    net = Army() if army else Formation(static=static)
    x, allowed, _, y = train_data
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = float("inf")
    for epoch in range(epochs):
        for ix in torch.randperm(len(y)).split(1024):
            scores = net(x[ix], allowed[ix])
            loss = cross_entropy(scores, y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        report = metrics(net, valid_data)
        print(json.dumps({"epoch": epoch + 1, **report}), flush=True)
        if report["ce"] < best:
            best = report["ce"]
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return restore_into(net, state)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=67233)
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--static", action="store_true")
    kind.add_argument(
        "--army", action="store_true", help="053 full army plus final observations"
    )
    args = p.parse_args()
    if args.output.exists() or args.epochs < 1:
        raise ValueError("new output and positive epoch count required")
    torch.set_num_threads(1)
    valid = read(args.data / "valid.pt", army=args.army)
    model = train(
        read(args.data / "train.pt", army=args.army),
        valid,
        static=args.static,
        army=args.army,
        seed=args.seed,
        epochs=args.epochs,
    )
    print(
        json.dumps(
            {
                "chosen": metrics(model, valid),
                "params": sum(t.numel() for t in model.parameters()),
            }
        )
    )
    save(args.output, model.state_dict())
