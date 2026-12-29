"""Cross-fit a four-way forecast of contact and mine identity by whole board."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.models.access import Forecast
from junqi.models.access_return import FOLDS
from junqi.models.access_return import networks as restore
from junqi.training.storage import records
from scripts.afterstate_pairs import load


def observations(path):
    for i, z in enumerate(records(path)):
        for f, items in enumerate(z["pair"]):
            for x in items:
                yield (i, f, x["t"], x["j"]), x


def batch(rows):
    x = torch.tensor([z["x"] for k, z in rows])
    y = torch.tensor([int(z["mine"]) + 2 * int(z["turn"] != 0) for k, z in rows])
    group = torch.tensor([k[0] % FOLDS for k, z in rows])
    return x, y, group


def learn(x, y, seed):
    torch.manual_seed(seed)
    net = Forecast()
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.02)
    for _ in range(24):
        for ids in torch.randperm(len(y)).split(384):
            opt.zero_grad()
            loss = cross_entropy(net(x[ids]), y[ids])
            loss.backward()
            opt.step()
    return net.eval()


def fit(path):
    torch.set_num_threads(1)
    x, y, group = batch(list(observations(path)))
    state = []
    for f in range(FOLDS):
        train = group != f
        state.append(learn(x[train], y[train], 820361 + f).state_dict())
    return state


@torch.no_grad()
def predict(nets, rows, held_out):
    x, _, group = batch(rows)
    p = torch.stack([net(x).double().softmax(-1) for net in nets])
    if held_out:
        return p[group, torch.arange(len(x))]
    return p.mean(0)


def metric(p, y):
    return " ".join(
        f"{z.item():.6f}"
        for z in (
            p.mean(),
            ((p - y) ** 2).mean(),
            -(
                y * p.clamp_min(1e-10).log() + (1 - y) * (1 - p).clamp_min(1e-10).log()
            ).mean(),
        )
    )


def evaluate(nets, path, held_out):
    rows = list(observations(path))
    x, y, _ = batch(rows)
    ps = predict(nets, rows, held_out)
    print(path.stem, "cross-fit" if held_out else "evaluation")
    for kind in ("all", "direct", "quiet"):
        ix = torch.tensor(
            [
                kind == "all" or (z["kind"] == kind and z["alt"] is not None)
                for _, z in rows
            ]
        )
        if not ix.any():
            continue
        attack = (y[ix] >= 2).double()
        loss = (y[ix] == 3).double()
        p = ps[ix]
        a = p[:, 2:].sum(-1)
        print(
            kind,
            int(ix.sum()),
            "contact",
            int(attack.sum()),
            "mine contact",
            int(loss.sum()),
        )
        print("attack", metric(a, attack))
        print("product", metric(a * x[ix, 0], loss))
        print("joint", metric(p[:, 3], loss))
        # Ranking diagnostic on the most exposed fifth, including tied scores.
        for k, z in (("mine alone", x[ix, 0]), ("joint", p[:, 3])):
            n = max(1, len(z) // 5)
            top = z >= z.topk(n).values[-1]
            print(k, int(top.sum()), int(loss[top].sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("test", nargs="*", type=Path)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.train:
        frozen = fit(args.dev)
        with args.output.open("xb") as file:
            torch.save(frozen, file)
    nets = restore(load(args.output))
    evaluate(nets, args.dev, True)
    for path in args.test:
        evaluate(nets, path, False)
