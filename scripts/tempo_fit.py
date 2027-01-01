"""Distil the first 32 replies per game. Select epochs on the last training group only."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import tempo_reply as net
from scripts import early_fit
from scripts import reexposure_games as games

CHECKPOINTS = (1, 2, 4, 8, 12, 16)
SEED = 17501


def positions(g):
    f = g["first"]
    players = [Memory(private_setup(g["board"], s), s, f) for s in range(2)]
    for k, e in enumerate(g["events"][:33]):
        s, i, j, *_ = e
        if k:
            v = players[s].decision()
            yield v, v.actions.index(rotate((i, j), s))
        for p in players:
            p.push(e)


def source(group, path):
    for g in games.stream(path):
        if group != g["group"]:
            raise ValueError("unexpected schedule")
        yield from positions(g)


def batches(actor, rows):
    items = []

    def pack():
        views, targets = zip(*items, strict=True)
        x = net.inputs(actor, views)
        return (
            x,
            torch.tensor(targets),
            torch.tensor([len(v.history) + 1 for v in views]),
        )

    for item in rows:
        items.append(item)
        if len(items) == 256:
            yield pack()
            items.clear()
    if items:
        yield pack()


def pack_training(actor, paths):
    train, valid = [], []
    for group, path in zip(early_fit.COHORTS, paths, strict=True):
        dest = valid if group == early_fit.COHORTS[-1] else train
        part = list(batches(actor, source(group, path)))
        print("examples", group, sum(len(y) for _, y, _ in part), flush=True)
        dest.extend(part)
    if not train or not valid:
        raise ValueError("need training and validation")
    return train, valid


def allowed(x, y):
    return torch.isfinite(x.reply.gather(1, y[:, None]).squeeze(1))


@torch.no_grad()
def evaluate(model, data):
    stats = Counter()
    for x, y, ply in data:
        keep = allowed(x, y)
        logits = model(x)
        stats["n"] += len(y)
        stats["blocked"] += int((~keep).sum())
        stats["loss"] += float(F.cross_entropy(logits[keep], y[keep], reduction="sum"))
        for name, z in [("fast", x.fast), ("reply", x.reply), ("new", logits)]:
            hits = z.argmax(1) == y
            stats[name] += int(hits.sum())
            for stop in (3, 8, 16):
                stats[name + str(stop)] += int((hits & (ply <= stop)).sum())
        for stop in (3, 8, 16):
            stats["n" + str(stop)] += int((ply <= stop).sum())
    stats["nll"] = stats.pop("loss") / (stats["n"] - stats["blocked"])
    return dict(stats)


def fit(train, checkpoints):
    torch.manual_seed(SEED)
    model = net.Policy()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for e in range(1, max(checkpoints) + 1):
        for i in torch.randperm(len(train)).tolist():
            x, y, _ = train[i]
            keep = allowed(x, y)
            if not keep.any():
                continue
            loss = F.cross_entropy(model(x)[keep], y[keep])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if e in checkpoints:
            yield e, model


def build(actor, paths):
    train, valid = pack_training(actor, paths)
    loss = {}
    for e, model in fit(train, CHECKPOINTS):
        scores = evaluate(model, valid)
        print("validate", e, scores, flush=True)
        loss[e] = scores["nll"]
    best = min(loss, key=loss.get)
    full = train + valid
    print(
        "refit",
        best,
        sum(len(y) for _, y, _ in full),
        sum(int((~allowed(x, y)).sum()) for x, y, _ in full),
        flush=True,
    )
    _, model = next(fit(full, [best]))
    return {"groups": early_fit.COHORTS, "epochs": best, "state": model.state_dict()}


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    if d["groups"] != early_fit.COHORTS or d["epochs"] not in CHECKPOINTS:
        raise ValueError("wrong training groups or duration")
    if any(not w.isfinite().all() for w in d["state"].values()):
        raise ValueError("nonfinite response model")
    with torch.random.fork_rng(devices=[]):
        model = net.Policy()
    model.load_state_dict(d["state"])
    return model.eval().requires_grad_(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("controls", type=Path, nargs=9)
    a = p.parse_args()
    torch.set_num_threads(1)
    games.ev.web.setup()
    data = build(games.ev.web.player.actor, a.controls)
    with a.output.open("xb") as stream:
        torch.save(data, stream)
    print("loaded", sum(p.numel() for p in load(a.output).parameters()))
