"""Score actual and available contacts separately, resampling whole initial boards."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.engagement import CONTACT, Engagement, encode, outcomes
from junqi.models.formation import restore_into
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.joint import Joint
from junqi.search.minefield import blend, relevant
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.pursuit_pairs import load


def setup(base, quick, equal, full):
    global search, networks
    torch.set_num_threads(1)
    search = load_actor(base).search
    networks = [restore_into(Engagement(), load(p)) for p in (quick, equal, full)]


@torch.no_grad()
def predict(v, ev):
    x = encode(search, v, ev)
    p = torch.stack([x[:, -12:]] + [model(x[None])[0] for model in networks])
    return x[:, CONTACT], p


def root_belief(model, v, ev, raw):
    """Mirror the default root just before tactical scoring and sampling."""
    rows = Joint(ev, raw, model.joint).rows if model.joint else raw.tolist()
    if model.field and relevant(v, Guard(v, ev)):
        rows = blend(ev, rows, model.field, model.share)
    return torch.tensor(rows, dtype=raw.dtype)


def positions(r):
    p = r["players"].index("new")
    mem = Memory(private_setup(r["initial"], p), p, r["first"])
    for t, event in enumerate(r["events"]):
        if event[0] == p:
            v = mem.decision()
            if any(v.board[j] == -13 for _, j in v.actions):
                yield t, p, v
        mem.push(event)


@torch.no_grad()
def measure(rows):
    result = defaultdict(lambda: torch.zeros(5, dtype=torch.float64))
    table = outcomes()
    for r in rows:
        replay(r)
        for t, p, v in positions(r):
            ev = Evidence(v.history, stable_sampling=True)
            exposed, belief = predict(v, ev)
            if not belief.isfinite().all() or not torch.allclose(
                belief.sum(-1), torch.ones_like(belief[..., 0])
            ):
                raise ValueError("invalid posterior")
            forecast = (belief @ table.flatten(1)).reshape(4, 25, 10, 3)
            corrected = torch.stack([root_belief(search, v, ev, p) for p in belief])
            if not torch.allclose(
                corrected.sum(-1), torch.ones_like(corrected[..., 0])
            ):
                raise ValueError("invalid root marginals")
            root = (corrected @ table.flatten(1)).reshape(4, 25, 10, 3)
            # The referee attaches outcomes only after all policies forecast.
            i, j = rotate(r["events"][t][1:3], p)
            action = torch.zeros_like(exposed)
            if j in ev.at:
                idx = ORIGINS.index(ev.at[j])
                action[idx, v.board[i] - 1] = 1
            if (action > exposed).any():
                raise ValueError("recorded attack was unavailable")
            ranks = torch.tensor(
                [(r["initial"][59 - k] if p else -r["initial"][k]) - 1 for k in ORIGINS]
            )
            target = table[ranks]
            if j in ev.at:
                event = r["events"][t][3]
                index = 0 if event == 4 else event - 1
                if event == 0 or target[idx, v.board[i] - 1, index] != 1:
                    raise ValueError("referee label mismatch")
            error = (forecast - target).square().sum(-1)
            root_error = (root - target).square().sum(-1)
            senior = action.clone()
            senior[:, :6] = senior[:, 9:] = 0
            for label, weight in [
                ("all", exposed),
                ("played", action),
                ("declined", exposed - action),
                ("senior", senior),
                ("early" if t < 24 else "late", action),
            ]:
                result[label][0] += weight.sum()
                result[label][1:] += (error * weight).sum((1, 2))
                result["root_" + label][0] += weight.sum()
                result["root_" + label][1:] += (root_error * weight).sum((1, 2))
            result["played_loss"][0] += (target[..., 1] * action).sum()
            result["played_loss"][1:] += (forecast[..., 1] * action).sum((1, 2))
    return {k: v.tolist() for k, v in result.items()}


def batch(path):
    rows = list(records(path))
    list(changes(rows))
    return [
        {
            "family": path.parent.name,
            "file": path.name,
            "start": k + 1,
            "metrics": measure(rows[k : k + 4]),
        }
        for k in range(0, 32, 4)
    ]


def summary(data):
    rng = np.random.default_rng(61123)
    ids = rng.choice(len(data), (10000, len(data)))
    types = ("all", "played", "declined", "senior", "early", "late")
    for key in (*types, "played_loss", *("root_" + t for t in types)):
        terms = np.array([r["metrics"].get(key, [0] * 5) for r in data])
        total = terms.sum(0)
        if key == "played_loss":
            print(key, total.round(3))
        elif total[0]:
            groups = terms[ids].sum(1)
            groups = groups[groups[:, 0] > 0]
            diff = (groups[:, 4:] - groups[:, 1:4]) / groups[:, 0:1]
            print(
                key,
                int(total[0]),
                (total[1:] / total[0]).round(6),
                np.quantile(diff, [0.025, 0.975], axis=0).round(6),
            )
    for family in ("six", "web", "scatter", "free"):
        a = np.array(
            [r["metrics"].get("played", [0] * 5) for r in data if r["family"] == family]
        )
        if len(a) and a[:, 0].sum() > 0:
            print(
                family, int(a[:, 0].sum()), (a[:, 1:].sum(0) / a[:, 0].sum()).round(6)
            )


def run(source, out, base, quick, equal, full, workers):
    paths = sorted(source.glob("*/*.jsonl"))
    if not paths:
        raise ValueError("missing swap records")
    data = []
    with (
        out.open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=setup, initargs=(base, quick, equal, full)
        ) as pool,
    ):
        for group in pool.map(batch, paths):
            for r in group:
                print(json.dumps(r), file=f)
            data.extend(group)
    summary(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "out", "base", "quick", "equal", "full"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
