"""Repeat the rear comparison on a frozen, single-observer input without outcomes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.conditional import compare
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.habits import Habit, forecast
from junqi.search.joint import MINES
from junqi.search.posterior import eligible
from junqi.search.rear import gains, proposals
from scripts.sampling_replay import observe
from scripts.teach_probe import best


@torch.no_grad()
def probe(incumbent, actor, v, habit, repeats):
    """Use the 051 decision before either rear check. Never condition on the result."""
    if (
        repeats < 1
        or incumbent.search.formation is not None
        or not actor.search.conditional_rear
    ):
        raise ValueError("expected 051, 054 and positive repeat count")
    prior = neural_prior(incumbent, v)
    dist = incumbent.search.refine(incumbent, v, prior)
    ev = Evidence(v.history, stable_sampling=actor.search.stable_sampling)
    guard = Guard(v, ev)
    first = best(v, dist)
    if dist.count(max(dist)) != 1 or not eligible(v, guard, first):
        return None
    actions = (first, proposals(v, first, guard, dist, prior))
    if actions[1] is None:
        return None
    pred = actor.search.distribution(ev, v.history).tolist()
    probs = forecast(actor.search.formation, v, ev, habit)
    p = float(probs @ MINES[:, first[1]].double())
    trials = []
    bands = []
    for i in range(repeats):
        args = actor, v, ev, pred, probs, actions
        old = gains(*args, replica=i) if p >= 0.4 else None
        band = compare(*args, replica=i)
        if i < 3:
            bands.append([asdict(point) for point in band])
        mid = band[1]
        trials.append(
            {
                "053": bool(old and min(old) > 0 and sum(old) > 0.02),
                "mean": mid.risk <= 1e-12
                and min(mid.short, mid.long) > 0
                and mid.short + mid.long > 0.02,
                "error": mid.accept,
                "054": all(point.accept for point in band),
            }
        )
    used = 3 if actor.search.confirm_rear else 1
    if repeats < used:
        raise ValueError("missing confirmation replicas")
    which = next((i for i in range(used) if not trials[i]["054"]), used - 1)
    return {
        "actions": actions,
        "band": bands[which],
        "trials": trials,
        "batch": which + 1,
    }


def run(incumbent, candidate, views, repeats):
    torch.set_num_threads(1)
    base, model = map(load_actor, (incumbent, candidate))
    for i, item in enumerate(json.loads(views.read_text())):
        result = probe(base, model, observe(item["v"]), Habit(), repeats)
        print(json.dumps({"index": i, "result": result}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("incumbent", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("--repeats", type=int, default=6)
    run(**vars(p.parse_args()))
