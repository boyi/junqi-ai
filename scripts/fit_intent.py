"""Fit expected terminal gains using a supervised model of the next masked decision."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy, mse_loss

from junqi.models.intent_value import SEEDS, WIDTH, Continuation, estimate, restore
from junqi.search.intent import public_child
from junqi.training.storage import records
from scripts.afterstate_pairs import load
from scripts.fit_clearance import folds
from scripts.fit_clearance import samples as returns
from scripts.habit_audit import score
from scripts.intent_rows import contexts
from scripts.search_arena import identical
from scripts.search_labels import replay_line

STEPS = (10, 20, 40, 80, 160)


def event(v, stage, j, events):
    if len(events) < 3 or events[1][1] == j:
        return 0
    u = public_child(v, stage, tuple(events[1]))
    probes = {(i, k) for i, k in u.actions if k == j and u.board[i] == 1}
    if not probes:
        return 0
    return 2 if tuple(events[2][1:3]) in probes else 1


def samples(folder, split):
    x, y, sources = returns(folder, split)
    trials = records(folder / (split + "-intent.jsonl"))
    outcomes = (r for r in records(folder / (split + ".jsonl")) if not r["blocked"])
    games = {}
    rows = []
    labels = []
    for job, z, r in zip(contexts(folder, split), trials, outcomes, strict=True):
        key, v, old, m, j = job
        if not (
            z["key"] == r["key"] == key
            and z["target"] == j
            and tuple(z["move"]) == m
            and tuple(z["old"]) == old
        ):
            raise ValueError("misaligned forecast")
        name, i, f, _ = key
        if name not in games:
            games[name] = list(records(folder / (name + ".jsonl")))
        ref = games[name][i]["pair"][f]
        p = r["side"]
        if score(ref, p) != r["base"]:
            raise ValueError("baseline score mismatch")
        b = ref["initial"]
        replay_line(b if not p else [-a for a in reversed(b)], v, m, r["line"])
        rows.append(z["features"])
        labels.append(event(v, m, j, r["line"]["events"]))
    xx = torch.cat([x.float(), torch.tensor(rows, dtype=torch.float32)], dim=1)
    if xx.shape != (len(y), WIDTH) or not torch.isfinite(xx).all():
        raise ValueError("invalid input features")
    return xx, y.float(), torch.tensor(labels), sources


def train(x, y, z, steps):
    checkpoints = {e: [] for e in steps}
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = Continuation()
        model.mean.copy_(x.mean(0))
        model.scale.copy_(x.std(0, unbiased=False).clamp_min(0.15))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.03)
        for i in range(1, max(steps) + 1):
            logits, points, marginal = model(x)
            # Only a training target. Deployment always marginalizes over the next action.
            chosen = points.gather(1, z[:, None]).squeeze(1)
            loss = (
                0.2 * cross_entropy(logits, z)
                + mse_loss(chosen, y)
                + mse_loss(marginal, y)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if i in checkpoints:
                checkpoints[i].append(
                    {k: v.clone() for k, v in model.state_dict().items()}
                )
    return checkpoints


def report(name, y, z, probs, pred):
    used = pred > 0
    print(
        name,
        len(y),
        "accepted",
        int(used.sum()),
        "changes",
        int((y[used] > 0).sum()),
        int((y[used] < 0).sum()),
        "net",
        float(y[used].sum()),
        "all",
        float(y.sum()),
        "mse",
        round(float(mse_loss(pred, y)), 6),
        "brier",
        round(float(mse_loss(probs[:, 2], (z == 2).float())), 6),
    )


def fit(x, y, z, sources):
    prob = {n: torch.empty((len(y), 3)) for n in STEPS}
    pred = {n: torch.empty_like(y) for n in STEPS}
    for held in folds(sources):
        for n, states in train(x[~held], y[~held], z[~held], STEPS).items():
            prob[n][held], pred[n][held] = estimate(restore(states), x[held])
    for n in STEPS:
        report(n, y, z, prob[n], pred[n])
    best = min(STEPS, key=lambda n: float(mse_loss(pred[n], y)))
    print("steps", best)
    return train(x, y, z, [best])[best]


def run(folder, output, verify, holdout):
    torch.set_num_threads(1)
    x, y, z, sources = samples(folder, "fit")
    states = fit(x, y, z, sources)
    if verify:
        if not identical(states, load(output)):
            raise ValueError("parameters changed")
    else:
        with output.open("xb") as f:
            torch.save(states, f)
    if holdout:
        u, v, w, other = samples(folder, "valid")
        if set(other) & set(sources):
            raise ValueError("overlapping sources")
        prob, pred = estimate(restore(states), u)
        report("holdout", v, w, prob, pred)
        for i in range(3):
            print(
                "class",
                i,
                int((w == i).sum()),
                round(float(prob[:, i].sum()), 2),
                float(v[w == i].sum()),
                float(v[(w == i) & (pred > 0)].sum()),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--holdout", action="store_true")
    run(**vars(p.parse_args()))
