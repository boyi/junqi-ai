"""Archive first offers, actual attacks and protected substitutions separately."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.models.shield import restore
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.mine_risk import (
    alternative,
    engineers,
    estimates,
    potential,
    uncertain,
)
from junqi.training.storage import append
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs


def opportunities(game):
    memory = [
        Memory(private_setup(game["initial"], p), p, game["first"]) for p in (0, 1)
    ]
    seen = set()
    for t, event in enumerate(game["events"]):
        p = event[0]
        v = memory[p].decision()
        old = rotate(event[1:3], p)
        targets = {j for i, j in v.actions if potential(v, (i, j))}
        use = old[1] if old[1] in targets and potential(v, old) else -1
        first = {j for j in targets if (p, j) not in seen}
        seen.update((p, j) for j in first)
        cells = first | ({use} if use >= 0 else set())
        if cells:
            ev = Evidence(v.history, stable_sampling=True)
            guard = Guard(v, ev)
            cells = sorted(j for j in cells if uncertain(guard, j))
            if cells:
                yield t, p, v, old, ev, guard, cells, first, use
        for mem in memory:
            mem.push(event)


def rows(actor, net, game):
    for t, p, v, old, ev, g, cells, first, use in opportunities(game):
        pred = estimates(actor.search, net, v, ev, g)
        for j in cells:
            played = j == use
            available = bool(engineers(v, j))
            alt = None
            if played and available:
                if choose(actor, v) != old:
                    raise ValueError("reference move differs from masked search")
                alt = alternative(actor, v, old, g)
            # Attach the referee label only after generation of the masked features.
            dst = 59 - j if p else j
            yield {
                "t": t,
                "side": p,
                "j": j,
                "first": j in first,
                "played": played,
                "available": available,
                "old": old if played else None,
                "alt": alt,
                "prob": pred[j],
                "mine": abs(game["initial"][dst]) == 11,
            }


def setup(base, weights):
    global a, model
    torch.set_num_threads(1)
    a = load_actor(base)
    model = restore(load(weights))


def group(row):
    return {"key": row["key"], "pair": [list(rows(a, model, r)) for r in row["pair"]]}


def collect(base, weights, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, weights)
    ) as pool:
        for n, row in enumerate(pool.map(group, inputs(source)), 1):
            append(output, [row])
            if n % 32 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("base", "weights", "source", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    collect(**vars(parser.parse_args()))
