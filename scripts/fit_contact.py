"""Fit a public rank estimator to the opponents actually encountered by search."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, bucket, private_setup, replay, rotate
from junqi.models.contact import LIMIT, Contact, encode, quotas, restore
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.training.storage import records, save


def init(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def examples(r):
    b = r["initial"]
    n = len(r["events"])
    if not 0 < n <= LIMIT:
        raise ValueError("bad opening length")
    replay(r, stop=n)
    memory = [Memory(private_setup(b, p), p, r["first"]) for p in (0, 1)]
    data = []
    for e in r["events"]:
        p = e[0]
        v = memory[p].decision()
        ev = Evidence(v.history)
        rows = actor.search.distribution(ev, v.history).tolist()
        x = encode(v, ev, rows)
        # The labels and actual move are read only after all features are fixed.
        y = [(b[59 - t] if p else -b[t]) - 1 for t in ORIGINS]
        i, j = rotate(e[1:3], p)
        target = ev.at.get(j)
        played = [int(t == target) * v.board[i] for t in ORIGINS]
        data.append((x, y, played))
        for mem in memory:
            mem.push(e)
    return tuple(
        np.asarray(z, dtype=d)
        for z, d in zip(
            zip(*data, strict=True), (np.float32, np.int64, np.int8), strict=True
        )
    )


def jobs(path, allowed, seen):
    for r in records(path):
        b = r["initial"]
        mirror = [-x for x in reversed(b)]
        key = min(tuple(b), tuple(mirror))
        if key in seen or any(bucket(h[30:]) not in allowed for h in (b, mirror)):
            raise ValueError("duplicate layout or wrong partition")
        seen.add(key)
        yield r


def collect(pool, jobs):
    rows = list(pool.map(examples, jobs, chunksize=4))
    if not rows:
        raise ValueError("empty split")
    x, y, a = (torch.from_numpy(np.concatenate(z)) for z in zip(*rows, strict=True))
    if not x[..., -24:-12].gather(-1, y.unsqueeze(-1)).all():
        raise ValueError("unsupported rank")
    return x, y, a


def errors(p, y):
    nll = -p.gather(-1, y.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8).log()
    senior = (p[..., 6:9].sum(-1) - ((y >= 6) & (y <= 8)).float()).square()
    bomb = (p[..., 9] - (y == 9).float()).square()
    return nll, senior, bomb


@torch.no_grad()
def score(net, valid):
    x, y, a = valid

    def predict(batch):
        if net is None:
            return batch[..., -12:].clamp_min(1e-7) * batch[..., -24:-12]
        return net(batch)

    p = torch.cat([quotas(predict(t), 40) for t in x.split(256)])
    losses = errors(p, y)
    return {
        name: [
            int(idx.sum()),
            *([float(v[idx].mean()) for v in losses] if idx.any() else []),
        ]
        for name, idx in (
            ("contact", x[..., 11].bool()),
            ("attack", a > 0),
            ("bomb", a == 10),
            ("senior", (a >= 7) & (a <= 9)),
        )
    }


def train(data, valid, epochs):
    torch.manual_seed(58105)
    net = Contact()
    x, y, _ = data
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    best = float("inf")
    print(json.dumps(dict(epoch=0, **score(None, valid))), flush=True)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x)).split(192):
            batch = x[idx]
            p = quotas(net(batch), 6)
            nll, senior, bomb = errors(p, y[idx])
            w = 0.2 + batch[..., 11] + batch[..., 13] + batch[..., 14] + batch[..., 15]
            loss = ((nll + senior + bomb) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        result = score(net, valid)
        print(json.dumps(dict(epoch=epoch, **result)), flush=True)
        if not result["contact"][0]:
            raise ValueError("missing contacts")
        value = sum(result["contact"][1:])
        if value < best:
            best = value
            chosen = {k: v.clone() for k, v in net.state_dict().items()}
    return restore(chosen)


def run(data, base, out, workers, epochs):
    if epochs < 1 or out.exists():
        raise ValueError("expected positive epochs and a fresh output")
    torch.set_num_threads(1)
    seen = set()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base,)) as pool:
        fit = collect(pool, jobs(data / "train.jsonl", range(8), seen))
        valid = collect(pool, jobs(data / "valid.jsonl", [8], seen))
    print(len(seen), len(fit[0]), len(valid[0]), flush=True)
    net = train(fit, valid, epochs)
    save(out, net.state_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=16)
    run(**vars(p.parse_args()))
