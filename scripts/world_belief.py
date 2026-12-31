"""Check the sampled rank distribution and an opponent-action reweighting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, reconstruct, rotate
from junqi.models.policy import encode
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from scripts import regroup_search as search
from scripts import world_games as worlds
from scripts import worlds128_eval as evaluation


@torch.no_grad()
def behavior(actor, v, samples):
    """Replay only past actions, with each simulated enemy seeing its own side."""
    check(v)
    if not samples or not v.history:
        raise ValueError("missing samples or observations")
    memories = [Memory(private_setup(b, 1), 1, v.history[0][0]) for b in samples]
    scores = []
    for p, i, j, outcome, _, red, black in v.history:
        if p:
            views = [m.decision() for m in memories]
            for view in views:
                check(view)
            data = encode(
                views,
                actor.encoder.history is not None,
                tactical=actor.prior is not None,
                informed=actor.informed,
            )
            probs = actor(data).double().softmax(1)
            move = rotate((i, j), 1)
            mass = [
                0.9 * float(q[u.actions.index(move)]) + 0.1 / len(u.actions)
                for q, u in zip(probs, views, strict=True)
            ]
            scores.append(np.log(mass))
        for m in memories:
            m.push((p, i, j, outcome, red, black))
    if not scores:
        raise ValueError("no observed opponent action")
    weights = np.exp(np.mean(scores, 0))
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("invalid action probabilities")
    return weights / weights.sum()


def predict(base, v, count):
    ev = Evidence(v.history, stable_sampling=True)
    origins = [t for t in ev.location if len(ev.options[t]) > 1]
    moved = np.array([ev.steps[t] > 0 for t in origins], dtype=bool)

    def indicators(samples):
        return np.eye(12)[-np.asarray(samples)[:, origins] - 1]

    unweighted = worlds.sample(base, v, count=count, flat=True)
    samples = worlds.sample(base, v, count=count)
    weights = behavior(base.actor, v, samples)
    y = indicators(samples)
    return (
        origins,
        moved,
        np.stack(
            [
                indicators(unweighted).mean(0),
                y.mean(0),
                (weights[:, None, None] * y).sum(0),
            ]
        ),
        float(1 / (weights @ weights)),
    )


def losses(origins, probs, initial):
    """Only this scorer receives the true opposing ranks, after predictions."""
    truth = np.eye(12)[-np.asarray(initial)[origins] - 1]
    return ((probs - truth) ** 2).sum(2)


@torch.no_grad()
def run(path, version):
    search.setup()
    base = search.reserve.player
    with path.open() as f:
        rows = list(map(json.loads, f))
    evaluation.schedule(rows, version)
    for count in (worlds.DRAWS, 64):
        result = defaultdict(list)
        effective = []
        tokens = defaultdict(int)
        for row in rows:
            if not (d := row.get("case")):
                continue
            v = reconstruct(
                private_setup(row["board"], 0), 0, row["first"], row["events"][: d["t"]]
            )
            origins, moved, p, ess = predict(base, v, count)
            effective.append(ess)
            loss = losses(origins, p, row["board"])
            for name, select in (("all", np.ones_like(moved)), ("moved", moved)):
                if select.any():
                    result[name].append(loss[:, select].mean(1))
                    tokens[name] += int(select.sum())
        for name, data in result.items():
            print(
                version,
                count,
                name,
                len(data),
                tokens[name],
                np.mean(data, 0).round(6),
                round(float(np.mean(effective)), 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--version", type=int, choices=evaluation.SIZES, default=128)
    run(**vars(p.parse_args()))
