"""Extract pre-action predictions independently of the observed game results."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.clearance_value import encode
from junqi.models.policy import load_actor
from junqi.search.access import offers
from junqi.search.clearance_plan import delays
from junqi.search.escort import strips_cover
from junqi.search.support import comparison
from junqi.training.branches import decision
from junqi.training.storage import append
from scripts.clearance_pairs import cases


def setup(root):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(root / "083.pt")


def inputs(job):
    key, r, item = job
    v = decision(r, key[-1])
    old = tuple(item["old"])
    prior = neural_prior(actor, v)
    s = actor.search
    prepared = offers(v, old)
    j, m, _, z = comparison(s.layout_net, s.forecasts, v, old, prior, prepared)
    if m != tuple(item["alt"]) or v.board[m[1]] or j != item["j"] or z[3] < 0:
        raise ValueError("mismatched offer")
    guard = prepared[1]
    blocked = delays(v.board, guard.known, old, m) or strips_cover(guard, old, m, j)
    row = {"key": key, "side": item["p"], "target": j, "move": m, "blocked": blocked}
    if not blocked:
        row["features"] = encode(s, v, prepared, old, m, j, prior)
    return row


def run(root, folder, group, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        n = 0
        for n, x in enumerate(pool.map(inputs, cases(folder, group)), 1):
            append(output, [x])
            if n % 64 == 0:
                print(n, x["key"][0], flush=True)
        print("total", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("group", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
