"""Fit on 164 through 171 only. Select the duration on the last historical cohort."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.envs.game import private_setup, reconstruct
from junqi.models.early_value import LATER, STEPS, EarlyValue, features
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reflection_chase

COHORTS = ("164", "165", "166", "167", "167b", "168", "169", "170", "171")
SEEDS = (17301, 17302, 17303, 17304)
EPOCHS = (1, 2, 4, 8, 16, 32)


def records(paths):
    for group, path in zip(COHORTS, paths, strict=True):
        for g in games.stream(path):
            if group != g["group"]:
                raise ValueError("not an eligible training cohort")
            for s in (0, 1):
                yield match.role(g, s)


def samples(g, steps=STEPS):
    own, f = private_setup(g["board"], 0), g["first"]
    for ply in steps:
        stop = f + ply
        if len(g["events"]) > stop:
            v = reconstruct(own, 0, f, g["events"][:stop])
            yield features(v), g["score"]


def training(rows, steps):
    x, y = zip(*(pair for g in rows for pair in samples(g, steps)), strict=True)
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def fit(data, seed, checkpoints):
    x, y = data
    torch.manual_seed(seed)
    net = EarlyValue(x.size(1))
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp(min=0.25))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.1)
    for epoch in range(1, max(checkpoints) + 1):
        for k in torch.randperm(len(y)).split(256):
            loss = F.binary_cross_entropy_with_logits(net(x[k]), y[k])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        if epoch in checkpoints:
            yield epoch, net


def duration(train, valid):
    x, y = valid
    predictions = {e: [] for e in EPOCHS}
    for seed in SEEDS:
        for e, net in fit(train, seed, EPOCHS):
            predictions[e].append(net(x).detach().sigmoid())
    errors = {
        e: float((torch.stack(z).mean(0) - y).square().mean())
        for e, z in predictions.items()
    }
    print(
        "selection",
        len(train[1]),
        len(y),
        float((0.5 - y).square().mean()),
        errors,
        flush=True,
    )
    return min(errors, key=errors.get)


def build(rows, steps=STEPS):
    bank = reflection_chase.armies(g for g in rows if g["first"])
    if len(bank) != 192 * len(COHORTS):
        raise ValueError("incomplete training layouts")
    train, valid = [
        training((g for g in rows if (g["group"] == COHORTS[-1]) == hold), steps)
        for hold in (False, True)
    ]
    n = duration(train, valid)
    data = tuple(torch.cat(pair) for pair in zip(train, valid, strict=True))
    models = [next(fit(data, seed, [n]))[1].state_dict() for seed in SEEDS]
    print("refit", n, len(data[1]), len(bank), data[0].size(1), flush=True)
    return {
        "groups": COHORTS,
        "steps": steps,
        "duration": n,
        "bank": bank,
        "models": models,
    }


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data["groups"] != COHORTS
        or data["duration"] not in EPOCHS
        or len(data["models"]) != len(SEEDS)
    ):
        raise ValueError("unexpected training cohort or fit")
    models = []
    for state in data["models"]:
        m = EarlyValue(len(state["mean"]), data.get("steps", STEPS))
        m.load_state_dict(state)
        if any(not x.isfinite().all() for x in state.values()) or m.scale.min() < 0.25:
            raise ValueError("invalid value network")
        models.append(m.eval().requires_grad_(False))
    return models, data["bank"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("controls", type=Path, nargs=len(COHORTS))
    p.add_argument("--later", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = build(list(records(args.controls)), LATER if args.later else STEPS)
    with args.output.open("xb") as f:
        torch.save(data, f)
    load(args.output)
