"""Learn from all feasible captures, never just those accepted by the policy."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.ambush import WIDTH
from junqi.models.ambush_net import SEEDS, Ambush, independent, load, predict, prior


def train(rows, seed):
    torch.manual_seed(seed)
    net = Ambush()
    x = rows[:, 10:].contiguous()
    y = (11 * (rows[:, 8] - 1) + rows[:, 9]).long()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.05))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]["lr"] = 0.0006
        for i in torch.randperm(len(x)).split(768):
            loss = F.cross_entropy(net(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            opt.step()
    return net.state_dict()


def evaluate(rows, nets):
    if not len(rows):
        return
    x = rows[:, 10:]
    a = rows[:, 6, None, None]
    v = torch.arange(1, 11)[None, :, None]
    b = torch.arange(11)[None, None, :]
    truth = ((rows[:, 8, None, None] == v) & (rows[:, 9, None, None] == b)).float()
    table = torch.stack([truth, independent(x), predict(nets, x)])
    for label, mask in [
        ("bomb", v == 10),
        ("larger", (v > a) & (v < 10)),
        ("back", (v < a) & (b >= a)),
        ("bait", (v <= 5) & (v < a) & (b >= a)),
        ("trap", (v == 10) | ((v < a) & (b >= a))),
    ]:
        p = (table * mask).sum((2, 3))
        errors = (p[1:] - p[0]).square()
        print(
            label,
            len(rows),
            int(p[0].sum()),
            p.mean(1).tolist(),
            errors.mean(1).tolist(),
        )


def run(path, weights, split, check):
    torch.set_num_threads(1)
    with np.load(path, allow_pickle=False) as z:
        n = int(z["groups"])
        a = torch.from_numpy(z["rows"])
    if (
        a.ndim != 2
        or a.shape[1] != WIDTH + 10
        or not torch.isfinite(a).all()
        or not 0 <= split < n
    ):
        raise ValueError("invalid table or split")
    g = a[:, 0]
    if (
        not ((g == g.long()) & (g >= 0) & (g < n)).all()
        or not (a[:, 6:10] == a[:, 6:10].long()).all()
    ):
        raise ValueError("invalid layout or labels")
    r, used, v, b = a[:, 6:10].T
    if not (
        (r >= 2)
        & (r <= 9)
        & (used >= 0)
        & (used <= 1)
        & (v >= 1)
        & (v <= 10)
        & (b >= 0)
        & (b <= 10)
        & (b != 1)
    ).all():
        raise ValueError("invalid outcomes")
    if not torch.isfinite(
        prior(a[:, 10:])[torch.arange(len(a)), v.long() - 1, b.long()]
    ).all():
        raise ValueError("label outside support")
    fit, test = a[g < split], a[g >= split]
    if not len(test) or (not check and not len(fit)):
        raise ValueError("empty partition")
    if not check:
        if weights.exists():
            raise FileExistsError(weights)
        states = [train(fit, seed) for seed in SEEDS]
        with weights.open("xb") as f:
            torch.save({"version": "104", "states": states}, f)
    nets = load(weights)
    print("train/test", split, n - split, len(fit), len(test))
    for name, rows in [
        ("senior", test[test[:, 6] >= 7]),
        ("played", test[(test[:, 6] >= 7) & (test[:, 7] > 0)]),
        ("junior", test[test[:, 6] < 7]),
    ]:
        print(name)
        evaluate(rows, nets)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("path", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("--split", type=int, required=True)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
