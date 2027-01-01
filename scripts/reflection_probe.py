"""Where does the same opening first change after reflection under a shared prior?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import opening_vote as vote
from junqi.search.reflection import action, average
from scripts import press_mirror
from scripts import reexposure_games as games

STEPS = ("before", "advantage", "horizon", "contact")


def divergence(a, b):
    for name in STEPS:
        if getattr(a, name) != getattr(b, name):
            return name
    return "agree"


@torch.no_grad()
def diagnose(base, g):
    x = press_mirror.compare(base, g)
    if x.get("same"):
        return x
    s, k = x["seat"], x["k"]
    v = reconstruct(private_setup(g["board"], s), s, g["first"], g["events"][:k])
    u = vote.mirror(v)
    raw = [neural_prior(base.actor, z) for z in (v, u)]
    shared = average((v, u), raw)
    for name, priors in (("search", raw), ("shared", shared)):
        pair = [
            vote.trace(base.actor, z, w, require_final=False)
            for z, w in zip((v, u), priors, strict=True)
        ]
        if any(y is None for y in pair):
            x[name + "_first"] = "other"
            continue
        a, b = pair[0][0], pair[1][0].aligned()
        x[name + "_stages"] = [[rotate(m, s) for m in y.moves()] for y in (a, b)]
        final = [rotate(y.contact, s) for y in (a, b)]
        stage = divergence(a, b)
        x[name + "_later"] = final != x[name]
        x[name + "_first"] = "later" if stage == "agree" and final != x[name] else stage
        if name == "shared" and x[name][0] != x[name][1]:
            q = tuple(rotate(m, s) for m in x[name])
            y = vote.forecast(base, v, q)
            if y != vote.forecast(base, u, tuple(map(action, q))):
                raise ValueError("orientation changed paired values")
            x["gain"] = y
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    games.ev.web.setup()
    rows = [diagnose(games.ev.web.player, g) for g in press_mirror.source(args.paths)]
    for r in rows:
        print(json.dumps(r, separators=(",", ":")))
    for name in ("search", "shared"):
        print(name, Counter(r.get(name + "_first", "same") for r in rows))
