"""Trace the two defence passes at a verified first divergence, from private input."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from junqi._engine import relays
from junqi.agents.inference import probabilities
from junqi.models.policy import encode
from junqi.search import balanced
from junqi.search.defences import danger, evaluate, features, options, sample
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.relay import propose
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.verify_containment import load_pair, read_run


def before_defence(actor):
    root = deepcopy(actor)
    root.search.defences = None
    root.search.relay = root.search.balanced = root.search.pooled = False
    return root


@torch.no_grad()
def defence_inputs(root, v):
    weights = probabilities(root, v)
    original = v.actions[weights.index(max(weights))]
    prior = root(encode([v], informed=True)).softmax(1)[0].tolist()
    e = Evidence(v.history)
    rows = root.search.distribution(e, v.history).tolist()
    g = Guard(v, e)
    ranks = dict(zip(ORIGINS, rows, strict=True))
    breaches = set()
    g.exposure(v, {i: ranks[t] for i, t in e.at.items()}, breaches=breaches)
    moves = options(v, g, breaches)
    if weights.count(max(weights)) != 1 or len(moves) < 2 or original not in moves:
        raise ValueError("no defence comparison at this prefix")
    return original, prior, e, rows, moves


@torch.no_grad()
def trace(root, base, candidate, v):
    original, prior, e, rows, moves = defence_inputs(root, v)
    actions, passes = [], []
    for model, draw in ((base, sample), (candidate, balanced.sample)):
        boards = list(draw(v, e, rows))
        args = model.search.defences, model.search.value, v, prior
        rest = e, rows, moves, boards, draw
        solo = evaluate(*args, original, *rest)
        if solo:
            # The value features depend on the first four boards. Rotate
            # blocks while holding combat and raid frequencies, moves and
            # confirmation fixed. Measure the gain gate alone, no re-ranking.
            gains = []
            for i in range(0, 16, 4):
                x = features(model.search.value, v, solo["moves"], prior,
                             boards[i:] + boards[:i], solo["counts"])
                q = model.search.defences(x)[:, 0].tolist()
                gains.append(q[1] - q[0])
            if abs(gains[0] - solo["gain"]) > 1e-5:
                raise ValueError("fixed proposal evaluation mismatch")
            solo["block_gains"] = gains
        interim = solo["moves"][1] if solo and solo["accept"] else original
        relay = propose(*args, interim, *rest)
        final = relay["moves"][1] if relay and relay["accept"] else interim
        if choose(model, v) != final:
            raise ValueError("trace disagrees with the policy")
        actions.append(final)
        passes.append(dict(solo=solo, interim=interim, relay=relay))
    # Fresh common samples after both choices. Never feed this back to search.
    estimates = [
        danger(v, draw(v, e, rows, tag="trace", count=128), actions, relays)
        for draw in (sample, balanced.sample)
    ]
    return dict(root=original, moves=actions, passes=passes, estimates=estimates)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "base", "summary"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "balanced")
    root = before_defence(old)
    folder = None
    for row in json.loads(args.summary.read_text())["changes"]:
        if folder != row["folder"]:
            folder = row["folder"]
            games, _ = read_run(Path(folder), "b")
        v = decision(games[row["game"] - 1], row["ply"] - 1)
        info = trace(root, old, new, v)
        if info["moves"] != list(map(tuple, row["moves"])):
            raise ValueError("unexpected moves")
        print(json.dumps(dict(row, **info)), flush=True)
