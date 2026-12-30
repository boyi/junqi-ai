"""Learn contact risk on disjoint past layouts, with a log-odds baseline."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.contact_risk import ContactRisk, restore

SEEDS = (71097, 71098, 71099)


def load_data(path):
    with np.load(path, allow_pickle=False) as z:
        keys, x, track = (torch.from_numpy(z[k]) for k in ("keys", "x", "path"))
        groups = int(z["groups"])
    if (
        not len(keys)
        or keys.shape != (len(x), 9)
        or track.shape != (len(x), 6, 29)
        or x.shape[1] != 44
    ):
        raise ValueError("invalid contact features")
    if (
        not torch.isfinite(x).all()
        or not torch.isfinite(track).all()
        or keys[:, 0].min() < 0
        or keys[:, 0].max() >= groups
    ):
        raise ValueError("invalid observations or layout indices")
    return keys, x, track, (keys[:, -1] == 10).float()


def fit(x, track, labels, temporal, seed):
    torch.manual_seed(seed)
    net = ContactRisk(x.shape[1], track.shape[2], temporal=temporal)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(0.1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for epoch in range(14):
        if epoch == 10:
            opt.param_groups[0]["lr"] = 0.001
        for idx in torch.randperm(len(labels)).split(512):
            opt.zero_grad()
            scores = net(x[idx], track[idx])
            loss = F.binary_cross_entropy_with_logits(scores, labels[idx])
            loss.backward()
            opt.step()
    return net.eval()


def recalibrate(prob, y):
    z = torch.logit(prob.double(), eps=1e-10)
    weights = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([weights], max_iter=64, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            weights[0] * z + weights[1], y.double()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return weights.detach().float()


@torch.no_grad()
def predictions(payload, x, path):
    raw = x[:, 1]
    slope, bias = payload["calibration"]
    out = {
        "061": raw,
        "scale": (torch.logit(raw.double(), eps=1e-10) * slope + bias)
        .sigmoid()
        .float(),
    }
    for mode in ("static", "track"):
        nets = restore(payload, mode)
        out[mode] = torch.cat(
            [
                torch.stack([net(x[idx], path[idx]).sigmoid() for net in nets]).mean(0)
                for idx in torch.arange(len(x)).split(2048)
            ]
        )
    return out


def measure(y, p):
    if not len(y):
        return {"n": 0}
    loss = F.binary_cross_entropy(p.double().clamp(1e-10, 1 - 1e-10), y.double())
    scores = (p - y).square().mean()
    alarms = p >= 0.5
    return {
        "n": len(p),
        "bombs": int(y.sum()),
        "loss": round(float(loss), 6),
        "brier": round(float(scores), 6),
        "alarms": int(alarms.sum()),
        "correct": int(y[alarms].sum()),
        "miss_below_01": int(y[p < 0.01].sum()),
    }


def report(keys, x, path, y, payload):
    scores = predictions(payload, x, path)
    senior = (keys[:, 6] >= 7) & (keys[:, 7] == 1)
    for mask in (torch.ones_like(senior), senior):
        for name, p in scores.items():
            print(name, measure(y[mask], p[mask]), flush=True)


def run(source, output, split, check):
    torch.set_num_threads(1)
    k, x, path, y = load_data(source)
    if check:
        payload = torch.load(output, map_location="cpu", weights_only=True)
        report(k, x, path, y, payload)
        return
    used = k[:, 0] < split
    if not (used.any() and (~used).any()):
        raise ValueError("need both training and held layouts")
    training = x[used], path[used], y[used]
    payload = {"calibration": recalibrate(x[used, 1], y[used])}
    print(
        "fit",
        int(used.sum()),
        int(y[used].sum()),
        "slope/bias",
        payload["calibration"].tolist(),
        flush=True,
    )
    for mode in ("static", "track"):
        payload[mode] = []
        for seed in SEEDS:
            net = fit(*training, mode == "track", seed)
            payload[mode].append(net.state_dict())
            print(mode, seed, flush=True)
    with output.open("xb") as f:
        torch.save(payload, f)
    report(k[~used], x[~used], path[~used], y[~used], payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=int, default=7040)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
