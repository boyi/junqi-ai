"""Paired Monte Carlo policy improvement from fixed-policy terminal returns."""

import argparse
from pathlib import Path

import torch

from junqi.models.bomb_value import COLUMNS, Panel, expectation
from junqi.training.storage import records


def data(source, lo, hi):
    public, teacher, returns, old = [], [], [], []
    for n, z in enumerate(records(source)):
        if n != z["group"]:
            raise ValueError("out of order or repeated layout")
        if n < lo:
            continue
        if "panel" in z:
            x = Panel(*z["panel"])
            q = expectation(x)
            if z["rank"] not in x.ranks or any(
                s not in (0, 0.5, 1) for s in z["scores"]
            ):
                raise ValueError("bad outcome label")
            if any(r[0] != z["old_bomb"] for r in x.rows):
                raise ValueError("mismatched choice")
            public.append(q)
            teacher.append(x.rows[x.ranks.index(z["rank"])])
            a, b = z["scores"]
            returns.append(a - b)
            old.append(z["old_bomb"])
        if n + 1 == hi:
            break
    else:
        raise ValueError("insufficient layouts")
    if not public:
        raise ValueError("no pairs")
    return (
        torch.stack(public),
        torch.tensor(teacher, dtype=torch.float64),
        torch.tensor(returns, dtype=torch.float64),
        torch.tensor(old, dtype=torch.bool),
    )


def fit(rows, y, *, penalty=250, draws=128):
    """One random weight per whole layout. Fit a correction to the short critic."""
    if (
        len(rows) < 2
        or rows.shape != (len(y), len(COLUMNS))
        or penalty <= 0
        or draws < 1
    ):
        raise ValueError("invalid design")
    mu = rows.mean(0)
    sd = rows.std(0, unbiased=False).clamp_min(0.12)
    x = (rows - mu) / sd
    x = torch.cat((torch.ones_like(x[:, :1]), x), 1)
    anchor = torch.zeros_like(mu)
    anchor[-2:] = 0.25
    residual = y - rows @ anchor
    rng = torch.Generator().manual_seed(910099)
    w = torch.empty((draws, len(x)), dtype=rows.dtype).exponential_(generator=rng)
    w = w / w.mean(1, keepdim=True)
    gram = (x.T * w[:, None, :]) @ x
    reg = torch.eye(x.shape[1], dtype=rows.dtype) * penalty
    reg[0, 0] = 0
    rhs = (w * residual) @ x
    params = torch.linalg.solve(gram + reg, rhs.unsqueeze(-1)).squeeze(-1)
    coeff = params[:, 1:] / sd
    offset = params[:, 0] - coeff @ mu
    return torch.cat((offset[:, None], coeff + anchor), dim=1)


def describe(name, d, spread, y, old):
    direction = 1 - 2 * old.double()
    change = y * direction
    print(
        name,
        "MSE",
        round(float((d - y).square().mean()), 5),
        "mean",
        round(float(d.mean()), 4),
    )
    for limit in (0, 0.04, 0.08, 0.12):
        u = d * direction > limit + spread
        print(
            "gate",
            limit,
            "changes",
            int(u.sum()),
            "spend",
            int((u & ~old).sum()),
            "save",
            int((u & old).sum()),
            "net",
            float(change[u].sum()),
            "up",
            int((change[u] > 0).sum()),
            "down",
            int((change[u] < 0).sum()),
        )


def evaluate(models, source, start, stop):
    x, _, y, old = data(source, start, stop)
    print(
        "validation",
        start,
        stop,
        "pairs",
        len(y),
        "old bomb",
        int(old.sum()),
        "contrast",
        int((y != 0).sum()),
    )
    describe("short", x[:, -2:].mean(1), 0.0, y, old)
    for name, w in models.items():
        pred = x @ w[:, 1:].T + w[:, 0]
        describe(name, pred.mean(1), pred.std(1, unbiased=False), y, old)


def run(source, output, split, stop, check, fit_only=False):
    if fit_only and check:
        raise ValueError("choose either fitting or evaluation")
    torch.set_num_threads(1)
    if not 0 < split < stop:
        raise ValueError("expected disjoint training and diagnostic layouts")
    if not check:
        x, teacher, y, old = data(source, 0, split)
        print(
            "fit",
            split,
            "pairs",
            len(y),
            "old bomb",
            int(old.sum()),
            "contrast",
            int((y != 0).sum()),
        )
        models = {"conditioned": fit(teacher, y), "public": fit(x, y)}
        with output.open("xb") as f:
            torch.save({"split": split, "columns": COLUMNS, "models": models}, f)
    state = torch.load(output, weights_only=True, map_location="cpu")
    if split != state["split"] or state["columns"] != COLUMNS:
        raise ValueError("feature or split mismatch")
    if not fit_only:
        evaluate(state["models"], source, split, stop)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=int, default=768)
    p.add_argument("--stop", type=int, default=992)
    p.add_argument("--check", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    run(**vars(p.parse_args()))
