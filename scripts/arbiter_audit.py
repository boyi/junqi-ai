"""Verify the full eligibility screen, then replace enemies at every possible new move."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import paired_reserve
from scripts import arbiter_eval as trial
from scripts.branch_audit import unchanged

scan = trial.scan
policy = scan.policy


@torch.no_grad()
def verify(item):
    g, r = item
    pairs = trial.offers(r)
    base = scan.ev.web.player
    own = private_setup(g["board"], 0)
    h, f = g["events"], g["first"]
    checked = []
    for x in r["rows"]:
        t = x["at"]
        v = reconstruct(own, 0, f, h[:t])
        hit = tuple(h[t][1:3])
        q = scan.player.inspect(v, hit)
        if q != pairs.get(t):
            raise ValueError("different screen, weight file or features")
        if not q:
            continue
        modes = [k for k, options in trial.ARMS.items() if q.use(*options)]
        if not modes:
            continue
        # Every allowed intervention requires an empty original and returned
        # plan. Use a representative of the accepting modes at this turn.
        mode, limit = trial.ARMS[modes[0]]
        agent = policy.Player(base, scan.player.weights, mode=mode, limit=limit)
        ref = agent.step(own, 0, f, h[:t])
        armies = paired_reserve.sample(
            base.actor, base.base.nets, v, count=12, seed=15502
        )
        if len(armies) != 12:
            raise ValueError("incomplete replacement")
        for i, b in enumerate(armies):
            for args in unchanged(v, b, f, h[:t]):
                # unchanged checks the entire public history and private view.
                # Recompute the model for both seats on each replacement.
                raw, plan = agent.step(*args)
                if (rotate(raw, args[1]), plan) != ref:
                    raise ValueError("replaced ranks affected move or plan")
                if i == 0 and agent.inspect(reconstruct(*args), hit) != q:
                    raise ValueError("replaced ranks affected scores")
        checked.append((t, len(set(map(tuple, armies))), ref[1].changed))
    if checked:
        return {"group": g["group"], "game": g["game"], "checked": checked}


def run(weights, screen, paths, workers, fresh):
    data = (item for item in trial.rows(paths, screen, fresh) if item[1]["rows"])
    total = 0
    with ProcessPoolExecutor(
        workers, initializer=scan.setup, initargs=(weights,)
    ) as pool:
        for r in pool.map(verify, data):
            if r:
                print(json.dumps(r), flush=True)
                total += len(r["checked"])
    print("done", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("screen", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--fresh", action="store_true")
    subset.add_argument("--extra", action="store_const", dest="fresh", const="extra")
    run(**vars(p.parse_args()))
