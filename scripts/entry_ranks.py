"""Vary only a recapturer's rank and one compensating slot at a fixed prefix."""

import json
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from random import Random

from junqi.envs.game import reconstruct
from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening, supported, token_support
from junqi.search.tree import Simulation
from scripts.entry_swap import ROOTS, ev

TAILS = {
    ("138", 63): [
        [0, 31, 6, 1, -1, -1],
        [1, 11, 6, 1, -1, -1],
        [0, 17, 11, 0, -1, -1],
        [1, 45, 46, 0, -1, -1],
    ],
    ("141b", 35): [[0, 31, 6, 1, -1, -1], [1, 7, 6, 1, -1, -1]],
}
RANKS = frozenset(range(2, 9))


def families():
    for record in json.loads(ROOTS.read_text()):
        key = record["group"], record["game"]
        if key in TAILS:
            h = record["events"] + TAILS[key]
            own = [0] * 30 + record["own"]
            yield key, h, reconstruct(own, 0, record["first"], h)


def variants(v):
    """One common reference formation. Match all seven alternatives by swaps."""
    e = Evidence(v.history)
    origin = e.at[6]
    if supported(e)[6] != RANKS:
        raise ValueError("expected a surviving B2 recapturer")
    mask = token_support(e)
    sampler = Sampler(e, [[1] * 12] * 25)
    rng = Random(144)
    for _ in range(256):
        base = sampler.draw(rng, fixed={origin: 7})
        slots = {
            base[k]: k for k in base if base[k] in RANKS and base[origin] in mask[k]
        }
        if slots.keys() == RANKS:
            break
    else:
        raise ValueError("could not build matched army family")
    for rank in sorted(RANKS):
        army = opening(v)
        for t, p in base.items():
            army[t] = -p
        j = slots[rank] if rank != 7 else origin
        army[origin], army[j] = army[j], army[origin]
        s = Simulation(army, v.history)
        if s.game.is_terminal() or s.decision() != v:
            raise ValueError("swap changed public evidence")
        yield rank, army


def play(job):
    key, h, k, b = job
    lines = [
        ev.arena.play(ev.web.player, b, h[0][0], seat, prefix=h) for seat in (0, 1)
    ]
    line, score = lines[0]
    if lines[0] != lines[1] or ev.arena.result(b, h[0][0], line) != score:
        raise ValueError("changed play across seats")
    return key, k, len(line), score, line[len(h) :]


def run(workers):
    jobs = [(key, h, k, b) for key, h, v in families() for k, b in variants(v)]
    choices = {}
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for key, k, n, score, line in pool.map(play, jobs):
            m = line[0][1:3]
            if choices.setdefault(key, m) != m:
                raise ValueError("hidden substitution affected decision")
            print(*key, k, n, score, line[:3], flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
