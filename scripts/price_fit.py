"""Train on the early blocks only. Later games never enter the scaler or optimizer."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models import price
from scripts import price_rows as data
from scripts.replan_eval import summary


def read(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row, (g, n, _, _) in zip(
        rows, data.trial.data.archive.prev.schedule(data.HISTORY), strict=True
    ):
        if (row["group"], row["game"]) != (g, n):
            raise ValueError("wrong schedule")
    return rows


def ridge(dx, y):
    d = dx.double()
    return torch.linalg.solve(
        d.T @ d + 80.0 * torch.eye(d.shape[1], dtype=torch.float64), d.T @ y.double()
    ).float()


def train(rows):
    if not rows or any(r["group"] not in data.FIT for r in rows):
        raise ValueError("not training blocks")
    torch.set_num_threads(1)
    x = torch.tensor([a for r in rows for a in r["states"]], dtype=torch.float32)
    y = torch.tensor(
        [r["base"] for r in rows for _ in r["states"]], dtype=torch.float32
    )
    # Give a short win as much total weight as a long draw.
    w = torch.tensor([1 / len(r["states"]) for r in rows for _ in r["states"]])
    w /= w.mean()
    torch.manual_seed(158)
    model = price.Prices()
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(0.25))
    z = model.standard(x)
    for seed, m in zip(price.SEEDS, model.models, strict=True):
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.025)
        for _ in range(12):
            for i in torch.randperm(len(x)).split(512):
                loss = F.binary_cross_entropy_with_logits(m(z[i]), y[i], weight=w[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
    model.eval()
    with torch.no_grad():
        pairs = [
            (r["pair"]["x"], r["pair"]["score"] - r["base"]) for r in rows if r["pair"]
        ]
        u, dy = map(torch.tensor, zip(*pairs, strict=True))
        a, b = model.standard(u).unbind(-2)
        pred = model(u)[..., 0]
        model.direct.copy_(ridge(b - a, dy))
        model.residual.copy_(ridge(b - a, dy - pred))
    return model


def report(model, rows):
    base = [r["base"] for r in rows]
    pairs = {
        i: (r["pair"]["score"], model.votes(r["pair"]["x"]))
        for i, r in enumerate(rows)
        if r["pair"]
    }
    print(
        "games",
        len(rows),
        "states",
        sum(len(r["states"]) for r in rows),
        "forks",
        len(pairs),
    )
    for mode in ("wide", *price.MODES):
        labels = list(base)
        chosen = 0
        for i, (score, scores) in pairs.items():
            if mode == "wide" or price.accepts(scores, mode):
                labels[i] = score
                chosen += 1
        print(mode, chosen, summary(labels, base, 4))


def run(path, output):
    print("layouts", data.layouts(), flush=True)
    rows = read(path)
    training = [r for r in rows if r["group"] in data.FIT]
    net = train(training)
    weights = {k: t.tolist() for k, t in net.state_dict().items()}
    with output.open("x") as dst:
        json.dump(weights, dst, separators=(",", ":"), allow_nan=False)
    model = price.load(json.loads(output.read_text()))
    print("fit")
    report(model, training)
    print("validation")
    report(model, [r for r in rows if r["group"] in data.VALID])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
