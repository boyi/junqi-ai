"""Fit on 142 to 151c. The labels and rollout features use separate samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.models import margin as model
from junqi.search.margin import DRAWS
from scripts import margin_games as schedule

data = schedule.data


def difference(scores):
    if len(scores) != 2 * DRAWS or any(y not in (0, 0.5, 1) for y in scores):
        raise ValueError("bad paired labels")
    return [b - a for a, b in zip(scores[::2], scores[1::2], strict=True)]


def read(path, groups):
    rows = []
    with path.open() as stream:
        for r, (g, n, _, _) in zip(
            map(json.loads, stream),
            schedule.games.archive.prev.schedule(groups),
            strict=True,
        ):
            if (r["group"], r["game"]) != (g, n):
                raise ValueError("changed schedule")
            if r["offer"]:
                difference(r["labels"])
                difference(r["draws"])
                for i in (0, 1):
                    if r["x"][i][-3] != sum(r["draws"][i::2]) / DRAWS:
                        raise ValueError("wrong input sample")
                rows.append(r)
    return rows


def ridge(z, y):
    d = z.double()
    return torch.linalg.solve(
        d.T @ d + 80 * torch.eye(d.shape[1], dtype=d.dtype), d.T @ y.double()
    ).float()


def train(rows):
    if not rows or any(r["group"] not in data.FIT for r in rows):
        raise ValueError("training split only")
    torch.set_num_threads(1)
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    dy = torch.tensor([difference(r["labels"]) for r in rows], dtype=torch.float32)
    mean = dy.mean(1)
    judge = model.Judge()
    judge.center.copy_(x.mean((0, 1)))
    judge.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(0.05))
    z = judge.normalize(x)
    diff = z[:, 1] - z[:, 0]
    judge.coeff[0] = ridge(diff, mean)
    judge.coeff[1] = ridge(diff, dy[:, 0])
    judge.coeff[2, : model.STATIC] = ridge(diff[:, : model.STATIC], mean)
    for seed, net in zip(model.SEEDS, judge.nets, strict=True):
        torch.manual_seed(seed)
        for layer in net.net:
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.05)
        for _ in range(10):
            for idx in torch.randperm(len(rows)).split(64):
                loss = (net(z[idx]) - mean[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
    return judge.eval()


def report(judge, rows):
    y = np.array([np.mean(difference(r["labels"])) for r in rows])
    estimates = [judge.predict(r["x"]) for r in rows]
    print(
        "pairs", len(rows), "MSE of zero", round(np.mean(y * y), 5), "all gain", y.sum()
    )
    for mode in model.MODES:
        p = np.array([e[mode] for e in estimates])
        take = p > model.MARGIN
        p0 = (p * y > 0).sum()
        print(
            mode,
            "MSE",
            round(np.mean((p - y) ** 2), 5),
            "right sign",
            p0,
            "of",
            sum(y != 0),
            "selected",
            sum(take),
            "gain",
            round(y[take].sum(), 3),
            "better",
            sum(take & (y > 0)),
            "worse",
            sum(take & (y < 0)),
        )


def run(source, output):
    print("layouts", schedule.layouts())
    rows = read(source, data.HISTORY + data.TEST)
    train_rows = [r for r in rows if r["group"] in data.FIT]
    judge = train(train_rows)
    with output.open("x") as dst:
        json.dump(
            {k: v.tolist() for k, v in judge.state_dict().items()},
            dst,
            separators=(",", ":"),
            allow_nan=False,
        )
    judge = model.load(json.loads(output.read_text()))
    for name, groups in (
        ("fit", data.FIT),
        ("validation", data.VALID),
        ("158", data.TEST),
    ):
        print(name)
        report(judge, [r for r in rows if r["group"] in groups])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
