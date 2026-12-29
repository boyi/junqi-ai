"""Fit relative and absolute scores on the same terminal branches."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import replay
from junqi.models.contrast import worlds
from junqi.models.policy import load_actor
from junqi.models.swing import Swing, design
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.paired_endings import offers, prefixes, sources
from scripts.search_labels import replay_line


def labels(v, army, actions, arm):
    lines = arm["lines"]
    if army != arm["army"] or Simulation(army, v.history).decision() != v:
        raise ValueError("unexpected referee army")
    for m, path in zip(actions, lines, strict=True):
        replay_line(army, v, m, path)
    ref = lines[0]["score"]
    if lines[0]["events"][0][3] != 0:
        raise ValueError("missing quiet reference")
    rows = []
    for path in lines[1:]:
        result = path["events"][0][3]
        if result not in (1, 2, 3):
            raise ValueError("unexpected battle")
        rows.append([result - 1, path["score"] - ref, path["score"] - 0.5])
    return torch.tensor(rows)


def example(actor, r, sample):
    t = sample["key"][2]
    replay(r)
    if t not in prefixes(r):
        raise ValueError("unexpected prefix")
    v = decision(r, t)
    actions = offers(v, neural_prior(actor, v))
    if (
        v.quiet != sample["quiet"]
        or not actions
        or actions != list(map(tuple, sample["actions"]))
    ):
        raise ValueError("masked proposal mismatch")
    x, mass = design(actor.search, v, actions[0], actions[1:])
    p = r["first"] ^ (t % 2)
    actual = r["initial"] if p == 0 else [-x for x in r["initial"][::-1]]
    armies = [actual] + [
        b for _, b in worlds(actor.search, v, tag="endings079", count=1)
    ]
    if len(armies) != 3:
        raise ValueError("unexpected sample count")
    y = torch.stack(
        [
            labels(v, b, actions, arm)
            for b, arm in zip(armies, sample["arms"], strict=True)
        ],
        dim=1,
    )
    if not mass[:, 1].gather(1, y[..., 0].long()).gt(0).all():
        raise ValueError("outcome outside support")
    return x, mass, y


def collect(actor, root, paired, split):
    games = {(name, k): r for name, k, r in sources(root, split)}
    seen = set()
    rows = []
    for i, sample in enumerate(records(paired / (split + ".jsonl"))):
        key = tuple(sample["key"])
        if key in seen or key[:2] not in games:
            raise ValueError("duplicate or unknown position")
        seen.add(key)
        x, mass, y = example(actor, games[key[:2]], sample)
        q = sample["quiet"]
        weight = (4 if q >= 48 else 2 if q >= 24 else 1) / len(y)
        rows.append(
            (
                x,
                mass,
                y,
                torch.full((len(y),), weight),
                torch.full((len(y),), q),
                torch.full((len(y),), i),
            )
        )
        if i % 500 == 499:
            print(split, i + 1, flush=True)
    out = [torch.cat(t) for t in zip(*rows, strict=True)]
    print(
        "collected",
        split,
        len(seen),
        len({k[:2] for k in seen}),
        len(out[2]),
        int((out[2][:, :, 1] != 0).sum()),
        flush=True,
    )
    return out


def objective(net, data, idx, target):
    x, _, y, weight, _, _ = data
    # All attacks at this prefix share exactly the same quiet continuation
    # in each world. Opponent rank and future events supply labels only.
    z = net(x[idx]).gather(1, y[idx, :, 0].long())
    error = (z - y[idx, :, target]).square().mean(1)
    return (weight[idx] * error).sum() / weight[idx].sum()


@torch.no_grad()
def report(net, data, target):
    x, mass, y, _w, q, _ = data
    net.eval()
    loss = objective(net, data, slice(None), target)
    # Evaluate without knowledge of the contact outcome, on the original
    # army only. q>=48 is a subset, never a separate independent sample.
    forecast = net.estimate(x, mass)[:, 0]
    diff = (forecast - y[:, 0, target]).square()
    return [round(float(x), 8) for x in (loss, diff.mean(), diff[q >= 48].mean())]


def fit(train, valid, seed, target, epochs):
    torch.manual_seed(seed)
    model = Swing()
    x, mass, *_ = train
    seen = x[mass[:, 1] > 0]
    model.mean.copy_(seen.mean(0))
    model.scale.copy_(seen.std(0).clamp_min(0.1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(192):
            opt.zero_grad(set_to_none=True)
            loss = objective(model, train, idx, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        metrics = report(model, valid, target)
        print(epoch, *metrics, flush=True)
        if metrics[0] < best:
            best = metrics[0]
            which = epoch
            params = deepcopy(model.state_dict())
    print("selected", target, which, best, flush=True)
    return params


def run(base, root, paired, output, seed, epochs):
    if epochs <= 0:
        raise ValueError("expected positive epochs")
    output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    actor = load_actor(base)
    data = {}
    for split in ("valid", "train"):
        data[split] = collect(actor, root, paired, split)
        torch.save(data[split], output / (split + ".pt"))
    for target, name in [(1, "relative"), (2, "absolute")]:
        state = fit(data["train"], data["valid"], seed, target, epochs)
        torch.save(state, output / (name + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "root", "paired", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=79103)
    parser.add_argument("--epochs", type=int, default=30)
    run(**vars(parser.parse_args()))
