"""Learn outcome and the next 16 plies of losses from on-policy contact pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models import duplex, position_net
from junqi.models.position_value import WIDTH


def read(path):
    with np.load(path, allow_pickle=False) as data:
        rows = torch.from_numpy(data["rows"])
        n = int(data["groups"])
    if (
        not len(rows)
        or rows.ndim != 2
        or rows.shape[1] != 2 * WIDTH + 7
        or not torch.isfinite(rows).all()
        or not (
            (rows[:, 0] >= 0) & (rows[:, 0] < n) & (rows[:, 0] == rows[:, 0].long())
        ).all()
        or not torch.isin(rows[:, 4], torch.tensor([0.0, 0.5, 1.0])).all()
        or not ((rows[:, 5:7] >= 0) & (rows[:, 5:7] <= 4)).all()
    ):
        raise ValueError("invalid contact rows")
    return n, rows[:, 7:].reshape(-1, 2, WIDTH).contiguous(), rows[:, 4:7]


def train(x, y, seed):
    torch.manual_seed(seed)
    model = duplex.Duplex()
    model.mean.copy_(x.mean((0, 1)))
    model.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(0.1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for epoch in range(10):
        if epoch == 7:
            opt.param_groups[0]["lr"] = 0.0005
        for i in torch.randperm(len(x)).split(512):
            pred = model(x[i])
            score = F.binary_cross_entropy_with_logits(pred[:, 0], y[i, 0])
            losses = F.poisson_nll_loss(pred[:, 1:], y[i, 1:])
            opt.zero_grad()
            (score + 0.12 * losses).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
    return model.state_dict()


def run(source, output, value, check):
    torch.set_num_threads(1)
    n, x, y = read(source)
    print("layouts", n, "pairs", len(x), flush=True)
    if not check:
        if output.exists():
            raise FileExistsError(output)
        states = [train(x, y, seed) for seed in duplex.SEEDS]
        with output.open("xb") as f:
            torch.save({"seeds": duplex.SEEDS, "states": states}, f)
    pred, losses = duplex.predict(duplex.load(output), x)
    nets = position_net.load(value)["contact"]
    a, b = (position_net.predict(nets, t)[0].mean(0) for t in x.unbind(1))
    for name, p in (
        ("direct", a),
        ("reply", 1 - b),
        ("blend", (1 + a - b) / 2),
        ("duplex", pred),
    ):
        print(
            name,
            "MSE",
            F.mse_loss(p, y[:, 0]).item(),
            "log loss",
            F.binary_cross_entropy(p, y[:, 0]).item(),
        )
    print("paired losses MSE", F.mse_loss(losses, y[:, 1:]).item())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "output", "value"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
