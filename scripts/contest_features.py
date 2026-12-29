"""Reconstruct each observation separately from its referee targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.army import features as army_features
from junqi.models.contest import features
from junqi.models.formation import distribution
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.posterior_examples import chunks


def init(path):
    global net
    torch.set_num_threads(1)
    net = load_actor(path).search.formation


def encode(v, pair, net):
    m, a = pair
    if m not in v.actions or a not in v.actions:
        raise ValueError("illegal proposal")
    ev = Evidence(v.history)
    g = Guard(v, ev)
    if (
        g.danger
        or g.forced
        or v.quiet >= 24
        or 11 not in g.known[m[1]]
        or len(g.known[m[1]]) == 1
    ):
        return None
    # 047 self-play uses the training distribution of shield counts.
    q = distribution(net, v, ev, encode=army_features)
    return features(v, g, m, a, q)


def batch(items):
    examples = []
    for game, targets in items:
        for t in targets:
            v = decision(game, t["ply"])
            data = encode(v, tuple(map(tuple, t["moves"])), net)
            if data is not None:
                x, p = data
                examples.append(dict(t, x=x, p=p))
    return examples


def aligned(games, targets):
    pending = {}
    for row in targets:
        pending.setdefault(row["game"], []).append(row)
    for group in games:
        yield [(g, pending.pop(g["game"], [])) for g in group]
    if pending:
        raise ValueError("unmatched games")


def collect(model, data, paired, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        for name, allowed in (("valid", [8]), ("train", range(8))):
            src = f"{name}.jsonl"
            games = chunks(records(data / src), allowed)
            jobs = aligned(games, records(paired / src))
            n = 0
            for rows in pool.map(batch, jobs):
                append(out / src, rows)
                n += len(rows)
            print(name, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "data", "paired", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=6)
    collect(**vars(p.parse_args()))
