"""Regress a terminal score difference, with an independent layout split."""

import argparse
import json
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.models.shelter import features, fit, gain
from junqi.search.shelter import candidates, proposal
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.habit_audit import score
from scripts.search_labels import replay_line
from scripts.shelter_labels import jobs


def encode(actor, job, item):
    _, i, name, r = job
    if (item["index"], item["model"]) != (i, name):
        raise ValueError("label order or teacher changed")
    for example in item["examples"]:
        t = example["t"]
        v = decision(r, t)
        p = r["events"][t][0]
        m = rotate(r["events"][t][1:3], p)
        prior = neural_prior(actor, v)
        z = proposal(v, m, prior, candidates(v, m))
        if json.loads(json.dumps(z)) != example["plan"]:
            raise ValueError("candidate does not follow from the visible position")
        x = features(actor, v, z, prior)
        # Verify the label only after reconstructing both candidate and input.
        b = r["initial"] if not p else [-a for a in r["initial"][::-1]]
        line = example["branch"]
        replay_line(b, v, z["moves"][1], line)
        y = line["score"] - score(r, p)
        if y != example["delta"]:
            raise ValueError("incorrect paired score")
        yield {"index": i, "t": t, "input": x.tolist(), "target": y}


def dataset(base, source, labels):
    actor = load_actor(base)
    jobs_ = list(jobs(source))
    for part in ("train", "valid"):
        samples = []
        items = records(labels / (part + ".jsonl"))
        for job, item in zip((j for j in jobs_ if j[0] == part), items, strict=True):
            samples.extend(encode(actor, job, item))
        yield samples


def evaluate(pred, y):
    mask = pred > 0.05
    return {
        "mse": float((pred - y).square().mean()),
        "changes": int(mask.sum()),
        "delta": float(y[mask].sum()),
    }


def train(data, out):
    def rows(samples):
        x = torch.tensor([r["input"] for r in samples])
        y = torch.tensor([r["target"] for r in samples])
        print(
            "positions",
            len(y),
            "games",
            len({r["index"] for r in samples}),
            "net",
            float(y.sum()),
        )
        return x, y

    (x, y), (v, z) = map(rows, data)
    for name, pred in (
        ("keep", torch.zeros_like(z)),
        ("mean", y.mean().expand_as(z)),
        ("short", v[:, 2:5].mean(1)),
    ):
        print(name, evaluate(pred, z))
    best = None
    for penalty in (8, 32, 128, 512):
        weights = fit(x, y, penalty)
        stats = evaluate(gain(v, weights), z)
        print(penalty, stats)
        if best is None or stats["mse"] < best[0]:
            best = stats["mse"], penalty, weights
    print("selected", best[1])
    with out.open("xb") as f:
        torch.save(best[2], f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "source", "labels", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    train(dataset(args.base, args.source, args.labels), args.out)
