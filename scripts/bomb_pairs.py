"""Collect one paired terminal reward at most per historical layout."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from junqi.envs.game import Memory, private_setup
from junqi.search.bomb_choice import offer, target
from junqi.training.storage import append, records
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.contact_trial import reference
from scripts.engineer_pairs import finish
from scripts.search_labels import replay_line


def candidates(row):
    for f, r in enumerate(row["pair"]):
        for p in (0, 1):
            events, pts, _ = reference(r, p, None, None)
            b = [-k for k in r["initial"][::-1]] if p else r["initial"]
            mem = Memory(private_setup(b, 0), 0, f ^ p)
            for t, e in enumerate(events):
                if not e[0] and 10 in mem.board:
                    old = tuple(e[1:3])
                    if target(mem, old) is not None:
                        v = mem.decision()
                        yield (f, p, t), v, old, b, events, pts
                mem.push(e)


def sample(item):
    n, row = item
    # Shuffle independently of outcomes. Each layout has at most one label.
    options = list(candidates(row))
    Random(990001 + n).shuffle(options)
    for key, v, old, b, ev, pts in options:
        pair = offer(agent.actor, v, old)
        if not pair:
            continue
        if choose(agent.actor, v) != old:
            raise ValueError("unexpected reference")
        alt = pair.keep if old == pair.bomb else pair.bomb
        base = {"events": ev[key[-1] :], "score": pts}
        replay_line(b, v, old, base)
        new = finish(b, v, alt, agent.actor, agent.actor)
        replay_line(b, v, alt, new)
        return {
            "group": n,
            "key": key,
            "old": old,
            "pair": pair,
            "points": pts,
            "line": new,
        }
    return {"group": n}


def run(base, sources, output, workers, check):
    if not check:
        output.touch(exist_ok=False)
    expected = records(output) if check else None
    count = 0
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        for n, z in enumerate(pool.map(sample, grouped(sources)), 1):
            if check:
                if json.loads(json.dumps(z)) != next(expected, None):
                    raise ValueError("different sample")
            else:
                append(output, [z])
            count += int("line" in z)
            if n % 32 == 0:
                print(n, count, flush=True)
    if check and next(expected, None) is not None:
        raise ValueError("extra sample")
    print("pairs", count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
