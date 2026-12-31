"""Stress-test the same public decision under weak and strong hidden attackers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import bucket, private_setup, reconstruct
from junqi.search.evidence import Evidence
from junqi.search.sampling import match, opening, supported
from junqi.search.tree import Simulation
from scripts.crossed_pairs import identity
from scripts.formation_arena import stream
from scripts.formation_eval import setup119
from scripts.formation_replay import compare
from scripts.formation_rescue import rescue


def alternatives(v, seed, repeats):
    """Construct alternatives without using the original enemy formation."""
    _, watch = rescue(v)
    ev = Evidence(v.history)
    options = supported(ev)[watch.attacker]
    origin = ev.at[watch.attacker]
    if repeats < 1 or 9 not in options:
        raise ValueError("invalid panel")
    rng = stream(seed, v.history)
    seen = set()
    for rank in sorted({min(options), 9}):
        for _ in range(repeats):
            for _attempt in range(4096):
                prefs = {
                    i: rng.sample(sorted(a), len(a)) for i, a in ev.options.items()
                }
                prefs[origin] = [rank]
                b = opening(v)
                for i, r in match(
                    prefs, sorted(prefs, key=lambda i: len(prefs[i]))
                ).items():
                    b[i] = -r
                half = [-x for x in b[:30][::-1]]
                if bucket(half) != 9 or identity(half) in seen:
                    continue
                try:
                    sim = Simulation(b, v.history)
                except ValueError:
                    continue
                if not sim.game.is_terminal() and sim.decision() == v:
                    seen.add(identity(half))
                    yield rank, b
                    break
            else:
                raise ValueError("could not fill both panels")


def jobs(sources, seed, repeats):
    seen = set()
    for src in sources:
        for row in map(json.loads, src.read_text().splitlines()):
            a, b = row["games"]
            if a == b:
                continue
            first, k = row["first"], row["k"]
            events = a["events"][:k]
            v = reconstruct(private_setup(row["board"], 0), 0, first, events)
            if b["events"][:k] != events or v in seen:
                raise ValueError("unpaired or duplicate prefix")
            seen.add(v)
            for rank, board in alternatives(v, seed, repeats):
                yield (
                    {
                        "board": board,
                        "name": str(rank),
                        "first": first,
                        "n": row["n"],
                        "events": events,
                    },
                    k,
                    True,
                    False,
                )


def run(output, sources, workers, seed, repeats):
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=setup119) as pool,
    ):
        for row in pool.map(compare, jobs(sources, seed, repeats)):
            a, b = row["games"]
            print(row["n"], row["name"], a["score"], b["score"], a != b, flush=True)
            print(json.dumps(row), file=f, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=12104)
    p.add_argument("--repeats", type=int, default=2)
    run(**vars(p.parse_args()))
