"""Train matched placement estimators with and without action likelihoods."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from junqi.models.choice_belief import Belief
from junqi.models.shield import WIDTH
from scripts.fit_shield import errors, log_prior


def read(path, ablate):
    x, mask, ratio, query, y = torch.load(path, map_location="cpu", weights_only=True)
    if not mask.gather(1, y[:, None]).all() or not query.any(1).all():
        raise ValueError("invalid supervision")
    if ablate:
        x[:, :, WIDTH:] = 0
        ratio.zero_()
    return x, mask, ratio, query, y


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    x, mask, ratio, query, y = data
    scores = torch.cat(
        [
            net(a, b, c)
            for a, b, c in zip(
                x.split(512), mask.split(512), ratio.split(512), strict=True
            )
        ]
    )
    return tuple(round(float(x), 8) for x in errors(scores, query, y))


def fit(net, train, valid, epochs, lr):
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    best, at, state = evaluate(net, valid), 0, deepcopy(net.state_dict())
    print(at, *best, flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(train[-1])).split(512):
            x, mask, ratio, query, y = (v[ids] for v in train)
            loss = errors(net(x, mask, ratio), query, y)[0]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
        metrics = evaluate(net, valid)
        print(epoch, *metrics, flush=True)
        if metrics[0] < best[0]:
            best, at, state = metrics, epoch, deepcopy(net.state_dict())
    print("selected", at, *best, flush=True)
    net.load_state_dict(state)


def train(choice, source, output, seed, ablate):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    initial = torch.load(choice, map_location="cpu", weights_only=True)
    net = Belief()
    net.prior.copy_(log_prior(initial["counts"]))
    for group, epochs, lr in (("fast", 10, 0.003), ("search", 12, 0.0007)):
        data = read(source / (group + "-train.pt"), ablate)
        valid = read(source / (group + "-valid.pt"), ablate)
        print(group, len(data[-1]), len(valid[-1]), flush=True)
        fit(net, data, valid, epochs, lr)
    with output.open("xb") as f:
        torch.save(
            {"choice": initial["choice"], "belief": net.state_dict(), "ablate": ablate},
            f,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("choice", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--seed", type=int, default=1191)
    train(**vars(parser.parse_args()))
